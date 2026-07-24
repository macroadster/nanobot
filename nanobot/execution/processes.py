"""Platform subprocess launch and process-tree cleanup for exec sessions."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
import sys
from contextlib import suppress
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from nanobot.execution._windows_job import WindowsJob

_IS_WINDOWS = sys.platform == "win32"


class ProcessTree:
    """Keep the root's streams and its native process-tree ownership together."""

    __slots__ = ("process", "_job")

    def __init__(self, process: asyncio.subprocess.Process, job: WindowsJob | None = None) -> None:
        self.process = process
        self._job = job

    async def terminate(self) -> None:
        """Stop descendants even if the root has already exited."""
        killed_group = False
        try:
            if self._job is not None:
                self._job.terminate()
            else:
                # Session leader => pgid == pid; the group outlives a root
                # that exited on its own, taking orphaned pipelines with it.
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(self.process.pid, signal.SIGKILL)
                    killed_group = True
            await _stop_root(self.process)
        finally:
            if killed_group:
                # Collect members that died without a living parent to wait()
                # them (common after killpg on pipelines).
                _reap_process_group(self.process.pid)
            _reap_pid(self.process.pid)

    def finish(self) -> None:
        """Release native ownership once the session has drained the streams."""
        if self._job is not None:
            self._job.release()
        _reap_pid(self.process.pid)


async def spawn_process_tree(
    command: str | list[str],
    cwd: str,
    env: dict[str, str],
    shell_program: str | None = None,
    login: bool = False,
    *,
    stdin: int = asyncio.subprocess.DEVNULL,
    capture_output: bool = True,
) -> ProcessTree:
    """Start a prepared command in its own process group or Windows job."""
    if isinstance(command, list):
        executable = shutil.which(command[0], path=env.get("PATH", ""))
        if executable is None:
            raise FileNotFoundError(f"Executable not found: {command[0]}")
        launch = [executable, *command[1:]]
    elif _IS_WINDOWS:
        program = shell_program or shutil.which("pwsh") or shutil.which("powershell") or "powershell"
        if PureWindowsPath(program).name.lower() in ("cmd", "cmd.exe"):
            env = {**env, "COMSPEC": program}
            launch = command
        else:
            command = _normalize_powershell_command(command)
            command = (
                "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n"
                "if ($PSVersionTable.PSVersion.Major -lt 6) { $OutputEncoding = [Console]::OutputEncoding }\n"
                "$PSDefaultParameterValues['Out-File:Encoding'] = 'utf8'\n"
                f"{command}\n"
                "if ($LASTEXITCODE -ne $null) { exit $LASTEXITCODE }"
            )
            launch = [program, "-NoProfile", "-NonInteractive", "-Command", command]
    else:
        program = shell_program or shutil.which("bash") or "/bin/bash"
        launch = [program]
        if login and Path(program).name.lower() in {"bash", "bash.exe", "zsh", "zsh.exe"}:
            launch.append("-l")
        launch.extend(["-c", command])

    job = _create_windows_job() if _IS_WINDOWS else None
    creationflags = job.creation_flags if job is not None else 0
    output = asyncio.subprocess.PIPE if capture_output else asyncio.subprocess.DEVNULL
    process = None
    try:
        if isinstance(launch, str):
            process = await asyncio.create_subprocess_shell(
                launch, stdin=stdin, stdout=output, stderr=output, cwd=cwd, env=env,
                creationflags=creationflags,
            )
        else:
            process = await asyncio.create_subprocess_exec(
                *launch, stdin=stdin, stdout=output, stderr=output, cwd=cwd, env=env,
                creationflags=creationflags,
                start_new_session=not _IS_WINDOWS,
            )
        if job is not None:
            job.assign_and_resume(process.pid)
        return ProcessTree(process, job)
    except BaseException:
        if job is not None:
            job.terminate()
        if process is not None:
            try:
                with suppress(asyncio.TimeoutError):
                    await _stop_root(process)
            finally:
                _reap_pid(process.pid)
        raise


def _normalize_powershell_command(command: str) -> str:
    stripped = command.lstrip()
    if not stripped or stripped[0] not in {"'", '"'}:
        return command

    quote = stripped[0]
    end = stripped.find(quote, 1)
    if end == -1 or (end + 1 < len(stripped) and not stripped[end + 1].isspace()):
        return command

    executable = stripped[1:end]
    looks_like_windows_executable = (
        bool(re.match(r"^[A-Za-z]:[\\/]", executable))
        or executable.startswith(r"\\")
        or executable.lower().endswith((".exe", ".cmd", ".bat", ".ps1"))
    )
    if not looks_like_windows_executable:
        return command

    leading = command[: len(command) - len(stripped)]
    return f"{leading}& {stripped}"


def _reap_process_group(pgid: int) -> None:
    """Reap exited children that belonged to process group *pgid*.

    After ``killpg``, pipeline members can die while their shell parent is
    already dead, so they reparent (to PID 1 or a subreaper) as zombies.
    ``waitid(P_PGID, ...)`` collects only that group — unlike
    ``waitpid(-1)``, it does not race asyncio's child watcher for
    unrelated ``create_subprocess_*`` children.
    """
    waitid = getattr(os, "waitid", None)
    p_pgid = getattr(os, "P_PGID", None)
    wexited = getattr(os, "WEXITED", None)
    wnohang = getattr(os, "WNOHANG", None)
    if waitid is None or p_pgid is None or wexited is None or wnohang is None:
        return
    while True:
        try:
            result = waitid(p_pgid, pgid, wexited | wnohang)
        except (ChildProcessError, ProcessLookupError):
            break
        except OSError as exc:
            logger.debug("_reap_process_group({}): {}", pgid, exc)
            break
        if result is None:
            break


def _reap_pid(pid: int) -> None:
    """Best-effort ``waitpid`` to reap a child and prevent zombies.

    Call this after killing or after normal completion of any subprocess
    as a safety net if asyncio has not reaped it.
    """
    waitpid = getattr(os, "waitpid", None)
    wnohang = getattr(os, "WNOHANG", None)
    if waitpid is None or wnohang is None:
        return
    try:
        waitpid(pid, wnohang)
    except (ProcessLookupError, ChildProcessError):
        # Already reaped, or not our child — both are fine.
        pass
    except OSError as exc:
        logger.debug("_reap_pid({}): {}", pid, exc)


async def _stop_root(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()
    await asyncio.wait_for(process.wait(), timeout=5.0)


def _create_windows_job() -> WindowsJob:
    from nanobot.execution._windows_job import WindowsJob

    return WindowsJob.create()
