# Can a plane describe visual keys?

Relative position decodes well from moving-object keys. Compressing those keys to the decoder plane loses most of their variation and most of the variation in native query scores. This test addresses linear subspaces. It leaves nonlinear surfaces and task-specific directions open.

## Moving object

Median held-out results across 48 layer and KV group combinations in Qwen2-VL-7B follow. The combinations share data and are correlated. Each cell uses one minus pooled squared error divided by pooled squared deviation from zero after centering.

| Readout or projection | Before mRoPE | After mRoPE | After mRoPE score reconstruction |
|---|---:|---:|---:|
| Ridge decoding of coordinates | .942 | .944 | — |
| Triangle to square coordinate decoding | .729 | .743 | — |
| Shuffled triangle labels to square | −1.826 | −1.824 | — |
| Linear prediction of K from coordinates | .239 | .243 | — |
| K projected onto coordinate regression span | .354 | .357 | .297 |
| K projected onto ridge decoder span | .035 | .035 | .041 |
| PCA 2 | .418 | .418 | .380 |
| PCA 4 | .662 | .662 | .566 |
| PCA 8 | .801 | .801 | .823 |
| PCA 16 | .888 | .889 | .917 |
| PCA 32 | .945 | .945 | .957 |

The best held-out two-PC reconstruction of K among the 48 combinations was .525. The L27 KV group shared by Q heads 7–13 had .384 for K and .435 for scores. Score results pool its seven queries, so they do not isolate individual heads.

## Design and limits

Run `.venv/bin/python -m experiments.visual_binding.key_fields.analyze_key_geometry` with the [competition audit](../2026-12-14-competition-audit/README.md) archives. The script verifies all 48 group hashes and checks rotated scores against cached native scores. Local features go to `output/binding_circuit/key-geometry/features.npz`. [Metrics](metrics.json) use index 4 times the zero-based layer offset from L16 plus the KV group index, 0 through 3.

- Four contiguous folds of 12 groups each hold out all layouts of a scene together. This exploratory analysis reuses both prior development and evaluation scenes. It uses no head screening.
- Pool visual keys with normalized pixel coverage of the moving object across 256 tokens. Within each group separately subtract the five-layout triangle mean and the three-layout square mean from both keys and coordinates. This uses the test set of layouts to define within-scene contrasts. It does not decode absolute position from a single image.
- Fit the encoder from coordinates to K by least squares and the decoder from K to coordinates by ridge regression with penalty 0.001 times the largest training Gram eigenvalue. Orthogonally project onto their respective spans or training principal components. The transfer check trains only on triangles and evaluates only on squares, which also changes the fixed shape and restricts test displacements to one axis per group. The shuffle control permutes training labels within each triangle block once per fold with seed 2026121404 plus fold index.
- For scores, hold each native last-token Q fixed and dot it with each centered pooled K in the same scene and shape block before and after projection. Pool errors over all seven Q heads sharing that K. Constant attention scaling cancels in the ratio. These are cross-layout score contrasts, without softmax, downstream computation or causal intervention.
- Separately average the entire 16 by 16 grid across training images and across test images, centering each map over patches. Two PCs retain .435 before and after rotation. Post-rotation grid coordinates decode at .929. The same grid locations occur in training and test, and systematic scene composition can contribute to the map.
- Pre-rotation keys in late layers already include upstream positional effects. Similar aggregate results across the final key rotation do not establish that mRoPE is dispensable. The restricted layouts and changing patch coverage leave intrinsic dimension unresolved.
