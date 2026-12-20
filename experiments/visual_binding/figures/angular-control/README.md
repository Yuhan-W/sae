# Angular control figures

Two landscape components from `results/2026-12-16-angular-control` (Qwen2-VL-7B-Instruct, three targets in one quadrant, multi-layer Q edit vs. one L21 residual write).

| Page | Shows |
|---|---|
| `angular-sweep.html` | Quarter dials, targets 30° apart: share of the 48 scene groups each color wins at each of 17 commands, with handover angles and the even split. |
| `scene-handovers.html` | Per-scene winner strips (48 groups × 17 commands, 30° apart) and joint vs. per-target accuracy across target spacing (45° grid, 30°, 20°, plus the 12-05 reference). |

## Rebuild

```sh
python3 prepare_data.py          # from this folder; writes data.js
../render.sh angular-control/angular-sweep.html angular-control/scene-handovers.html
```

`prepare_data.py` reads the run outputs read-only and stores their SHA-256 hashes in `DATA.inputs`. `figure.js` and `figure.css` are this experiment's drawing code and styles.

## Values new to these figures

- Per-scene winners at each command, recomputed from `full{36,60}_gap*.json`.
- Handover angles: where the mean shares of neighboring objects cross, linearly interpolated between commands.
- `data.js` also holds 95% group-bootstrap bands (5,000 draws, seed 2026121700) and key-field summaries that the current pages do not draw.

## Conventions within this experiment

- Lower, middle and higher targets are a square, circle and triangle in blue `#3d5bd9`, saffron `#e3a21a` and teal `#12917f`; the center or absent color is gray `#d4d5da`.
- Method names: "Multi-layer Q" (archived 12-05 axes, L16–27 queries) and "One L21 write" (residual vector after L21).
- The 12-05 grid point (all three in 17 of 24) comes from a different scene distribution and is shown only as a reference.
