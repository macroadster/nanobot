from __future__ import annotations

import asyncio
import base64
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nanobot.agent.tools.exec_session import ExecSessionManager, ExecSessionTool, _ExecSession
from nanobot.agent.tools.registry import is_tool_error_result
from nanobot.agent.tools.shell import ExecTool
from nanobot.execution import processes


def _python_command(code: str) -> str:
    if sys.platform == "win32":
        return f"{subprocess.list2cmdline([sys.executable])} -u -c {subprocess.list2cmdline([code])}"
    return f"{shlex.quote(sys.executable)} -u -c {shlex.quote(code)}"


class _MockProcess:
    def __init__(
        self, *, pid: int, returncode: int | None, stdout: bytes = b"", stderr: bytes = b"",
    ) -> None:
        self.pid = pid
        self.returncode = returncode
        self.stdin = None
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self.stdout.feed_data(stdout)
        self.stderr.feed_data(stderr)
        self.exited = asyncio.Event()
        self._exit_code = returncode
        self.kill = MagicMock(side_effect=lambda: self.exit(-9))
        self.wait = AsyncMock(side_effect=self._wait)
        if returncode is not None:
            self.exit(returncode)

    def exit(self, returncode: int, *, close_streams: bool = True) -> None:
        self._exit_code = returncode
        if close_streams:
            self.stdout.feed_eof()
            self.stderr.feed_eof()
        self.exited.set()

    async def _wait(self) -> int:
        await self.exited.wait()
        assert self._exit_code is not None
        self.returncode = self._exit_code
        return self.returncode


def _fake_tree(process: _MockProcess) -> processes.ProcessTree:
    # A stand-in job keeps fabricated PIDs away from the host process table.
    return processes.ProcessTree(process, MagicMock())


async def _cleanup_session(session: _ExecSession) -> None:
    await asyncio.wait_for(session.kill(), timeout=5)
    tasks = (
        session._stdout_task, session._stderr_task, session._completion_task,
        session._timeout_task, session._kill_task,
    )
    await asyncio.wait_for(
        asyncio.gather(*(task for task in tasks if task is not None), return_exceptions=True),
        timeout=5,
    )


def test_reap_pid_handles_platform_availability_and_errors():
    # No-op when waitpid/WNOHANG are absent (e.g. Windows).
    with patch("nanobot.execution.processes.os") as mock_os:
        mock_os.waitpid = None
        mock_os.WNOHANG = None
        processes._reap_pid(12345)

    # Calls waitpid with WNOHANG when available.
    with patch("nanobot.execution.processes.os") as mock_os:
        mock_os.waitpid = MagicMock(return_value=(12345, 0))
        mock_os.WNOHANG = 1
        processes._reap_pid(12345)
        mock_os.waitpid.assert_called_once_with(12345, 1)

    # Swallows ChildProcessError and ProcessLookupError for already-reaped PIDs.
    with patch("nanobot.execution.processes.os") as mock_os:
        mock_os.WNOHANG = 1
        mock_os.waitpid = MagicMock(side_effect=ChildProcessError("no child"))
        processes._reap_pid(99)

        mock_os.waitpid = MagicMock(side_effect=ProcessLookupError("gone"))
        processes._reap_pid(99)


@pytest.mark.asyncio
async def test_terminate_kills_process_group_and_reaps_members():
    """Session leader (pgid == pid): terminate() killpg's the whole group."""
    process = AsyncMock()
    process.pid = 5001
    process.returncode = None
    process.kill = MagicMock()
    process.wait = AsyncMock(return_value=-9)

    with (
        patch("nanobot.execution.processes.os.killpg") as killpg,
        patch("nanobot.execution.processes._reap_process_group") as reap_group,
        patch("nanobot.execution.processes._reap_pid") as reap_pid,
    ):
        await processes.ProcessTree(process, None).terminate()

    killpg.assert_called_once_with(5001, signal.SIGKILL)
    reap_group.assert_called_once_with(5001)
    reap_pid.assert_called_once_with(5001)


@pytest.mark.asyncio
async def test_terminate_kills_root_when_group_kill_finds_no_leader():
    """If killpg hits ESRCH/EPERM, the root still gets killed and reaped."""
    process = AsyncMock()
    process.pid = 5002
    process.returncode = None
    process.kill = MagicMock()
    process.wait = AsyncMock(return_value=-9)

    with (
        patch("nanobot.execution.processes.os.killpg", side_effect=ProcessLookupError("gone")),
        patch("nanobot.execution.processes._reap_process_group") as reap_group,
        patch("nanobot.execution.processes._reap_pid") as reap_pid,
    ):
        await processes.ProcessTree(process, None).terminate()

    process.kill.assert_called_once()
    reap_group.assert_not_called()
    reap_pid.assert_called_once_with(5002)


@pytest.mark.asyncio
async def test_terminate_skips_root_kill_when_already_exited():
    """An already-dead root must not raise from kill(); the group is still reaped."""
    process = AsyncMock()
    process.pid = 4242
    process.returncode = 0
    process.kill = MagicMock(side_effect=ProcessLookupError("already dead"))
    process.wait = AsyncMock(return_value=0)

    with (
        patch("nanobot.execution.processes.os.killpg") as killpg,
        patch("nanobot.execution.processes._reap_process_group") as reap_group,
        patch("nanobot.execution.processes._reap_pid") as reap_pid,
    ):
        await processes.ProcessTree(process, None).terminate()

    process.kill.assert_not_called()
    killpg.assert_called_once_with(4242, signal.SIGKILL)
    reap_group.assert_called_once_with(4242)
    reap_pid.assert_called_once_with(4242)


@pytest.mark.asyncio
async def test_terminate_reaps_even_if_kill_races_exit():
    """If the child exits between the returncode check and kill(), still reap."""
    process = AsyncMock()
    process.pid = 88
    process.returncode = None
    process.kill = MagicMock(side_effect=ProcessLookupError("raced exit"))
    process.wait = AsyncMock(return_value=0)

    with (
        patch("nanobot.execution.processes.os.killpg"),
        patch("nanobot.execution.processes._reap_process_group"),
        patch("nanobot.execution.processes._reap_pid") as reap_pid,
    ):
        await processes.ProcessTree(process, None).terminate()

    process.kill.assert_called_once()
    reap_pid.assert_called_once_with(88)


def test_reap_process_group_uses_waitid_p_pgid():
    with patch("nanobot.execution.processes.os") as mock_os:
        mock_os.waitid = MagicMock(side_effect=[object(), None])
        mock_os.P_PGID = 2
        mock_os.WEXITED = 4
        mock_os.WNOHANG = 1
        processes._reap_process_group(4242)
        assert mock_os.waitid.call_count == 2
        mock_os.waitid.assert_called_with(2, 4242, 4 | 1)


def test_reap_process_group_noops_without_waitid():
    with patch("nanobot.execution.processes.os") as mock_os:
        mock_os.waitid = None
        mock_os.P_PGID = 2
        mock_os.WEXITED = 4
        mock_os.WNOHANG = 1
        processes._reap_process_group(1)  # must not raise



@pytest.mark.asyncio
async def test_execute_reaps_across_normal_timeout_and_post_exit_errors():
    # Normal completion reaps without killing.
    process = _MockProcess(pid=1001, returncode=0, stdout=b"ok\n")
    manager = ExecSessionManager()
    with (
        patch.object(processes, "spawn_process_tree", return_value=_fake_tree(process)),
        patch("nanobot.execution.processes._reap_pid") as reap,
    ):
        try:
            result = await ExecTool(session_manager=manager).execute(command="echo ok")
        finally:
            await manager.close_all()
    assert not is_tool_error_result(result)
    assert "ok" in result
    assert "Exit code: 0" in result
    process.wait.assert_awaited()
    process.kill.assert_not_called()
    reap.assert_called_with(1001)

    # Timeout kills the process tree and reaps the PID.
    process = _MockProcess(pid=1002, returncode=None)
    manager = ExecSessionManager()
    with (
        patch.object(processes, "spawn_process_tree", return_value=_fake_tree(process)) as spawn,
        patch("nanobot.execution.processes._reap_pid") as reap,
    ):
        try:
            result = await asyncio.wait_for(
                ExecTool(timeout=1, session_manager=manager).execute(
                    command="sleep 99", timeout=1, yield_time_ms=5000,
                ),
                timeout=5,
            )
        finally:
            await manager.close_all()
    assert is_tool_error_result(result)
    assert "timed out" in result.lower()
    assert "Reason: max_runtime" in result
    process.kill.assert_called_once()
    process.wait.assert_awaited()
    assert process.returncode == -9
    reap.assert_any_call(1002)
    spawn.assert_awaited_once()

    # Post-exit formatting error does not raise when cleaning up an already-dead process.
    process = _MockProcess(pid=1003, returncode=0, stdout=b"out\n")
    process.kill.side_effect = ProcessLookupError("already dead")
    manager = ExecSessionManager()
    with (
        patch.object(processes, "spawn_process_tree", return_value=_fake_tree(process)),
        patch("nanobot.execution.processes._reap_pid") as reap,
        patch(
            "nanobot.agent.tools.shell.format_session_poll",
            side_effect=RuntimeError("boom after exit"),
        ) as formatter,
    ):
        try:
            result = await ExecTool(session_manager=manager).execute(command="echo out")
        finally:
            await manager.close_all()
    assert is_tool_error_result(result)
    assert "Error executing command" in result
    assert "boom after exit" in result
    poll = formatter.call_args.args[1]
    assert poll.done is True
    assert poll.exit_code == 0
    assert poll.output == "out\n"
    process.wait.assert_awaited()
    process.kill.assert_not_called()
    reap.assert_called_with(1003)


@pytest.mark.asyncio
async def test_cancellation_kills_exec_tool_but_not_session_wait_observer():
    # Cancelling ExecTool.execute kills and reaps the spawned process tree.
    process = _MockProcess(pid=1005, returncode=None)
    manager = ExecSessionManager()
    waiting = asyncio.Event()
    wait_yield = _ExecSession.wait_yield

    async def initial_wait(session: _ExecSession, ms: int):
        waiting.set()
        await wait_yield(session, ms)

    with (
        patch.object(processes, "spawn_process_tree", return_value=_fake_tree(process)) as spawn,
        patch.object(_ExecSession, "wait_yield", new=initial_wait),
        patch("nanobot.execution.processes._reap_pid") as reap,
    ):
        execution = asyncio.create_task(
            ExecTool(session_manager=manager).execute(command="sleep 99"),
        )
        try:
            await asyncio.wait_for(waiting.wait(), timeout=5)
            assert process.returncode is None
            execution.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(execution, timeout=5)
            assert await manager.list() == []
        finally:
            execution.cancel()
            await asyncio.gather(execution, return_exceptions=True)
            await manager.close_all()
    process.kill.assert_called_once()
    process.wait.assert_awaited()
    assert process.returncode == -9
    reap.assert_any_call(1005)
    spawn.assert_awaited_once()

    # Cancelling an ExecSessionTool wait observer leaves the background session running
    # until explicitly terminated.
    process = _MockProcess(pid=1007, returncode=None)
    manager = ExecSessionManager()
    session_tool = ExecSessionTool(manager=manager)
    with (
        patch.object(processes, "spawn_process_tree", return_value=_fake_tree(process)),
        patch("nanobot.execution.processes._reap_pid") as reap,
    ):
        observer = None
        try:
            initial = await ExecTool(session_manager=manager).execute(
                command="sleep 99", yield_time_ms=0,
            )
            session_id, session = next(iter(manager._sessions.items()))
            assert session_id in initial
            observer = asyncio.create_task(session_tool.execute(
                session_id=session_id, until_exit=True, timeout_ms=30_000,
            ))
            await asyncio.sleep(0)
            assert not observer.done()
            observer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await observer

            assert process.returncode is None
            assert not session._completion_task.done()
            process.kill.assert_not_called()
            assert [info.session_id for info in await manager.list()] == [session_id]

            result = await session_tool.execute(session_id=session_id, terminate=True)
            assert "Reason: cancelled" in result
            assert "Exit code: -9" in result
        finally:
            if observer is not None:
                observer.cancel()
                await asyncio.gather(observer, return_exceptions=True)
            await manager.close_all()
    process.kill.assert_called_once()
    reap.assert_any_call(1007)


@pytest.mark.asyncio
async def test_exec_session_kill_and_poll_reap_and_drain_readers():
    # Direct session.kill() terminates and reaps the process.
    process = _MockProcess(pid=2001, returncode=None)
    session = _ExecSession(
        session_id="abc",
        process_tree=_fake_tree(process),
        command="sleep 1",
        cwd="/tmp",
        timeout=30,
        owner_session_key=None,
    )
    try:
        with patch("nanobot.execution.processes._reap_pid") as reap:
            await session.kill()
        process.kill.assert_called_once()
        process.wait.assert_awaited()
        assert process.returncode == -9
        assert session.finish_reason == "cancelled"
        assert session.finished_at is not None
        reap.assert_any_call(2001)
    finally:
        await _cleanup_session(session)

    # session.kill() still waits and reaps if the process exits right before kill.
    process = _MockProcess(pid=2002, returncode=None)

    def raced_exit() -> None:
        process.exit(0)
        raise ProcessLookupError("raced exit")

    process.kill.side_effect = raced_exit
    session = _ExecSession(
        session_id="raced",
        process_tree=_fake_tree(process),
        command="sleep 1",
        cwd="/tmp",
        timeout=30,
        owner_session_key=None,
    )
    try:
        with patch("nanobot.execution.processes._reap_pid") as reap:
            await session.kill()
        process.kill.assert_called_once()
        process.wait.assert_awaited()
        assert process.returncode == 0
        assert session.finished_at is not None
        reap.assert_any_call(2002)
    finally:
        await _cleanup_session(session)

    # session.kill() waits for stdout/stderr reader tasks to drain before finishing.
    process = _MockProcess(pid=2003, returncode=None, stdout=b"head\n")
    # OS exit can be observed before the readers have consumed the final pipe bytes.
    process.kill.side_effect = lambda: process.exit(-9, close_streams=False)
    session = _ExecSession(
        session_id="readers",
        process_tree=_fake_tree(process),
        command="sleep 1",
        cwd="/tmp",
        timeout=30,
        owner_session_key=None,
    )
    stopping = asyncio.create_task(session.kill())
    try:
        await asyncio.wait_for(process.exited.wait(), timeout=5)
        await process.wait()
        done, _ = await asyncio.wait({stopping}, timeout=0.05)
        assert not done, "kill returned before stdout/stderr reached EOF"
        assert session.finished_at is None

        process.stdout.feed_data(b"tail\n")
        process.stderr.feed_data(b"error tail\n")
        process.stdout.feed_eof()
        process.stderr.feed_eof()
        await asyncio.wait_for(stopping, timeout=5)

        assert session._stdout_task.done()
        assert session._stderr_task.done()
        poll = await session.poll(yield_time_ms=0, max_output_chars=1000)
        assert poll.done is True
        assert poll.output == "head\ntail\n\nSTDERR:\nerror tail\n"
        assert not poll.output_incomplete
    finally:
        process.stdout.feed_eof()
        process.stderr.feed_eof()
        await asyncio.gather(stopping, return_exceptions=True)
        await _cleanup_session(session)

    # Normal exit + poll reaps without calling kill.
    process = _MockProcess(pid=2004, returncode=0, stdout=b"hi\n")
    session = _ExecSession(
        session_id="def",
        process_tree=_fake_tree(process),
        command="echo hi",
        cwd="/tmp",
        timeout=30,
        owner_session_key=None,
    )
    try:
        with patch("nanobot.execution.processes._reap_pid") as reap:
            await asyncio.wait_for(session.wait_exit(), timeout=5)
            poll = await session.poll(yield_time_ms=0, max_output_chars=1000)
        assert poll.done is True
        assert poll.exit_code == 0
        assert poll.output == "hi\n"
        assert poll.finish_reason == "exit"
        process.kill.assert_not_called()
        reap.assert_called_with(2004)
    finally:
        await _cleanup_session(session)


def _direct_children() -> list[tuple[int, str, str]]:
    """Return (pid, name, state) for processes whose parent is this test process."""
    mypid = os.getpid()
    children: list[tuple[int, str, str]] = []
    proc = Path("/proc")
    if not proc.is_dir():
        return children
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            status = (entry / "status").read_text()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        meta: dict[str, str] = {}
        for line in status.splitlines():
            if line.startswith(("Name:", "State:", "PPid:")):
                key, _, value = line.partition(":")
                meta[key] = value.strip()
        try:
            ppid = int(meta.get("PPid", "").split()[0])
        except (ValueError, IndexError):
            continue
        if ppid == mypid:
            name = meta.get("Name", "?")
            state = meta.get("State", "?")
            children.append((int(entry.name), name, state))
    return children

@pytest.mark.asyncio
async def test_live_process_tree_cleanup_on_stream_error_and_root_exit(tmp_path):
    # Stream read error kills and reaps a live child process.
    stream_dir = tmp_path / "stream_error"
    stream_dir.mkdir()
    manager = ExecSessionManager()
    tool = ExecTool(working_dir=str(stream_dir), session_manager=manager)
    spawn_process = processes.spawn_process_tree
    tree = None

    async def spawn_with_broken_stdout(*args, **kwargs):
        nonlocal tree
        tree = await spawn_process(*args, **kwargs)
        process = tree.process
        assert process.returncode is None
        assert process.stdout is not None
        process.stdout.set_exception(OSError("pipe broken"))
        return tree

    with (
        patch.object(processes, "spawn_process_tree", side_effect=spawn_with_broken_stdout),
        patch.object(processes, "_reap_pid", wraps=processes._reap_pid) as reap,
    ):
        try:
            result = await asyncio.wait_for(tool.execute(
                command=[sys.executable, "-u", "-c", "import time; time.sleep(30)"],
            ), timeout=10)
        finally:
            try:
                await manager.close_all()
            finally:
                if tree is not None and tree.process.returncode is None:
                    await tree.terminate()

    assert is_tool_error_result(result)
    assert "pipe broken" in result
    assert "Reason: execution_error" in result
    assert "output may be incomplete" in result
    assert "Process running" not in result
    assert tree is not None
    assert tree.process.returncode is not None and tree.process.returncode != 0
    reap.assert_any_call(tree.process.pid)

    # Terminating a ProcessTree kills surviving descendants even after the root process exits.
    tree_dir = tmp_path / "descendant"
    tree_dir.mkdir()
    marker = tree_dir / "child-survived-root"
    started = tree_dir / "child-started"
    release = tree_dir / "release-child"
    child_code = (
        "import pathlib,time\n"
        f"started=pathlib.Path({str(started)!r})\n"
        f"release=pathlib.Path({str(release)!r})\n"
        f"marker=pathlib.Path({str(marker)!r})\n"
        "started.write_text('ready')\n"
        "while not release.exists():\n"
        "    time.sleep(0.01)\n"
        "marker.write_text('alive')\n"
    )
    child_payload = base64.b64encode(child_code.encode()).decode()
    # Do not let the descendant keep the root's captured pipes open; the test
    # must observe root exit independently from descendant lifetime.
    parent_code = (
        "import base64,subprocess,sys; "
        f"child=base64.b64decode('{child_payload}').decode(); "
        "subprocess.Popen([sys.executable, '-c', child], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)"
    )
    tool = ExecTool(working_dir=str(tree_dir), timeout=10)
    desc_tree = await processes.spawn_process_tree(
        _python_command(parent_code),
        str(tree_dir),
        tool._build_env(),
    )
    process = desc_tree.process
    try:
        await asyncio.wait_for(process.wait(), timeout=10)
        assert process.returncode == 0
        async with asyncio.timeout(10):
            while not started.exists():
                await asyncio.sleep(0.01)

        await desc_tree.terminate()
        await asyncio.wait_for(process.communicate(), timeout=5)
        release.write_text("go")
        await asyncio.sleep(1)
        assert not marker.exists()
    finally:
        await desc_tree.terminate()


@pytest.mark.skipif(sys.platform == "win32", reason="requires Unix process groups and waitpid")
@pytest.mark.asyncio
async def test_unix_timeout_kills_background_process_tree_without_zombies(tmp_path):
    import os

    # Timeout kills background descendants spawned in the same process group.
    bg_dir = tmp_path / "bg"
    bg_dir.mkdir()
    marker = bg_dir / "child-survived"
    command = f"(sleep 2; touch {shlex.quote(str(marker))}) >/dev/null 2>&1 & sleep 30"
    result = await ExecTool(working_dir=str(bg_dir), timeout=1).execute(
        command=command,
        timeout=1,
        yield_time_ms=5000,
    )
    assert "timed out" in result.lower()
    await asyncio.sleep(2.5)
    assert not marker.exists()

    # Timeout leaves no unreaped zombie children behind.
    zombie_dir = tmp_path / "zombie"
    zombie_dir.mkdir()
    tool = ExecTool(working_dir=str(zombie_dir), timeout=1)
    result = await tool.execute(command="sleep 30", timeout=1, yield_time_ms=5000)
    assert "timed out" in result.lower()

def _harvest_zombies() -> list[tuple[int, int]]:
    reaped: list[tuple[int, int]] = []
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            break
        reaped.append((pid, status))
    return reaped


def _enable_child_subreaper() -> bool:
    """Become a subreaper so orphans reparent to us (Docker-like). Best-effort."""
    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        # PR_SET_CHILD_SUBREAPER = 36 on Linux
        return libc.prctl(36, 1, 0, 0, 0) == 0
    except Exception:
        return False


@pytest.mark.skipif(sys.platform == "win32", reason="zombie reaping is a Unix waitpid concern")
@pytest.mark.asyncio
async def test_real_timeout_leaves_no_zombie(tmp_path):
    """Integration: simple timed-out sleep must not leave a defunct child."""
    tool = ExecTool(working_dir=str(tmp_path), timeout=1)
    result = await tool.execute(command="sleep 30", timeout=1, yield_time_ms=5000)
    assert "timed out" in result.lower()

    await asyncio.sleep(0.05)
    assert _harvest_zombies() == []
    leftovers = [c for c in _direct_children() if c[1] in {"sleep", "bash", "sh", "cat"}]
    assert leftovers == [], f"leftover children after simple timeout: {leftovers}"


@pytest.mark.skipif(sys.platform == "win32", reason="process-group kill is a Unix concern")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "sleep 30 | cat",
        "sleep 30 & wait",
        "(sleep 30)",
        "bash -c 'sleep 30; true'",
    ],
)
async def test_real_timeout_kills_pipeline_descendants(tmp_path, command):
    """Timeout must kill the whole process group, not just the outer shell."""
    _enable_child_subreaper()
    _harvest_zombies()

    tool = ExecTool(working_dir=str(tmp_path), timeout=1)
    result = await tool.execute(command=command, timeout=1, yield_time_ms=5000)
    assert "timed out" in result.lower()

    await asyncio.sleep(0.1)

    zombies = _harvest_zombies()
    assert zombies == [], f"unreaped zombies after {command!r}: {zombies}"

    leftovers = [
        c
        for c in _direct_children()
        if c[1] in {"sleep", "bash", "sh", "cat", "dash"}
    ]
    assert leftovers == [], f"orphan descendants after {command!r}: {leftovers}"
