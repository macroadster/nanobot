import type { McpPresetInfo, McpPresetsPayload } from "@/lib/types";

export function installedMcpPresetsFromPayload(payload: McpPresetsPayload): McpPresetInfo[] {
  return payload.presets.filter((preset) => {
    if (preset.source === "agent-plugin" || preset.enabled === false) return false;
    if (preset.runtime_status === "failed") return false;
    return preset.installed && preset.configured;
  });
}
