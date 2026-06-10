# Gu·Arena — Log Viewer

A React + TypeScript dashboard for inspecting the CSV round logs that
`visualization/logger.py` writes during a DQN-Arena run.

The aesthetic mirrors the pygame renderer so the dashboard reads as one
continuous product — deep dark canvas, hot-pink accent, mono telemetry.

## Run it

```bash
cd dashboard
npm install          # or pnpm i / yarn
npm run dev          # http://127.0.0.1:5173
```

Then drop any file matching `logs/round_<YYYYMMDD>_<HHMMSS>_<NNN>.csv`
onto the landing zone. To unlock walls + food + rule events in the
replay, drop the matching `.world.json` sidecar at the same time
(select both files in the picker, or drag-drop both together).

Without the sidecar the replay falls back to positional-only mode; the
header pill switches between `+WORLD` (green) and `POS ONLY` (muted) so
the state is always obvious.

## Build a static bundle

```bash
npm run build        # outputs dashboard/dist/
npm run preview      # serves the built bundle
```

## What it shows

| # | Panel              | Notes |
|---|--------------------|-------|
| 1 | Summary cards      | total steps · alive/total · winner agent · total kills |
| 2 | Energy timeline    | one line per agent in agent palette; line breaks at death |
| 3 | Survival curve     | step-after area of `alive_count`; "ROUND END" reference |
| 4 | Action distribution| small multiples: per-agent histogram of the 7 actions |
| 5 | Round replay       | SVG grid with play/pause, 4 speeds, scrub slider, fading motion trails |

## Log files

`visualization/logger.py` writes two files per round:

| File                          | Contents |
|------------------------------|----------|
| `round_*.csv`                | one row per agent per step — the canonical training log (pandas-loadable) |
| `round_*.world.json` (opt-in)| `GameConfig` snapshot, static walls, food cells per step, rule-proposal events |

The dashboard reads them together so the replay grid can paint walls,
food, and the rule-event chip with the proposal payload. Phase 4 will
fill `proposal` / `accepted` / `reason` in `rule_events`; until then
the chip reads `RULE PAYLOAD · PENDING PHASE 4 ARBITER`.

## Stack

- Vite 5 + React 18 + TypeScript (strict)
- `papaparse` for CSV parsing
- `recharts` for the timeline / area / histogram charts
- inline SVG for the grid replay
- vanilla CSS Modules — no UI framework

## Project layout

```
src/
├── App.tsx, App.module.css     # top-level shell + reveal animation
├── main.tsx                    # ReactDOM bootstrap
├── types.ts                    # ParsedLog and friends
├── lib/
│   ├── parseLog.ts             # CSV → ParsedLog (derived stats inline)
│   ├── agentColors.ts          # palette matching the pygame renderer
│   └── actionLabels.ts         # action-id → label / glyph
├── styles/
│   ├── tokens.css              # design tokens (palette, fonts, spacing)
│   └── global.css              # reset + ambient texture
└── components/
    ├── Card.tsx                # shared panel chrome (label + index + slot)
    ├── DropZone.tsx            # landing screen
    ├── Header.tsx              # post-load top strip
    ├── SummaryCards.tsx        # 4 KPI tiles
    ├── EnergyChart.tsx
    ├── SurvivalChart.tsx
    ├── ActionHistogram.tsx
    └── GridReplay.tsx
```
