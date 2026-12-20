# Field experiments figures

Source: [`../../results/2026-12-16-field-experiments/`](../../results/2026-12-16-field-experiments/) (read-only). The run README holds the method, controls and provenance.

| Page | Claim | Data |
|---|---|---|
| `field-decomposition.html` | The centered score edit splits exactly into a shared part and a receiver-specific part. Arms that keep the receiver's key layout steer (78–86%); arms that remove it weaken or fail (0–39%). | `fields_grid` (groups 0–23), `extended_grid` (60–83), `paired_grid` (84–107); thin bars from the matching `*_angle` files |
| `ray-distance.html` | One L21 write reaches objects in different directions (20/24 scenes reach all three) but not nearer objects on one line (3/24). Pushing along the line goes from the queried object straight to the middle or far object. | `summary.json` (`scans.{grid,ray}.reachable`, `all_three`), `dense_ray` (winner per scene and step) |

Rebuild:

```sh
python3 prepare_data.py
../render.sh field-experiments/field-decomposition.html field-experiments/ray-distance.html
```

`prepare_data.py` recomputes top-1 hits per trial from the raw candidate logits. Its totals match `summary.json`. It records SHA-256 hashes of every input in `DATA.inputs`.

New to these figures, not in the run README: the stacked count of winners along the dense line for c ≤ 1.75 (class 4, a color absent from the scene, occurs in 8 of 1,536 cells including the extra points beyond 1.75).

Within this experiment:
- Arms that keep the receiver's key layout are navy `#1f2a5c`; arms that remove it are gray `#a7abbb`.
- The ray's objects use one warm ramp from near to far: `#f0c46e`, `#d5822a`, `#7a3f10`. The queried object is `#dcd6cb`. Rings show reach out of 24 in ink.
- Both pages use Schibsted Grotesk only, plus KaTeX.

Not shown:
- The key-predicted query directions: transpose, pseudoinverse, ridge and key contrast.
- The hull test with inside and outside flanks.
- Paired margin intervals.
- Per-trial outcomes (still in `data.js` as 3 × 24 matrices).
