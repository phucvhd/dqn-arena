/**
 * Action-id → label / glyph mapping.
 *
 * Matches the action constants in environment/arena.py:
 *   0 UP, 1 DOWN, 2 LEFT, 3 RIGHT, 4 EAT, 5 ATTACK, 6 PROPOSE RULE
 */

export const N_ACTIONS = 7;

export const ACTION_LABELS: readonly string[] = [
  'UP',
  'DOWN',
  'LEFT',
  'RIGHT',
  'EAT',
  'ATTACK',
  'RULE',
];

export const ACTION_GLYPHS: readonly string[] = [
  '↑',
  '↓',
  '←',
  '→',
  '○', // eat
  '×', // attack
  '§', // propose rule
];

export function actionLabel(actionId: number | null | undefined): string {
  if (actionId == null) return '—';
  return ACTION_LABELS[actionId] ?? '?';
}
