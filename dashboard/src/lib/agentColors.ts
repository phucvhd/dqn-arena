/**
 * Agent colour table — mirrors visualization/renderer.py exactly so that
 * agent #N looks the same in the pygame window and in the dashboard.
 */

export const AGENT_COLORS = [
  '#4FD9F4', // 0 cyan
  '#9D5EE6', // 1 purple
  '#FFA94D', // 2 orange
  '#2DC4A0', // 3 teal
  '#F7D04A', // 4 yellow
  '#E66C4D', // 5 red-orange
  '#F47CC8', // 6 light pink
  '#C8C8DC', // 7 silver
] as const;

export function agentColor(agentId: number): string {
  return AGENT_COLORS[agentId % AGENT_COLORS.length] ?? '#C8C8DC';
}
