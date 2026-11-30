# Test-split geometry: bootstrap CIs, IID vs composition

Source: 18 `geometry.json` files on Burst,
`/scratch/jm11683/sae/runs/sae_analysis/qwen2vl7b_seed20261115_g200_full/geometry_test_{iid,composition}_L{6,13,27}_seed{0,1,2}/`.
Qwen2-VL-7B, SAE width 4096, k 32; baselines random SAE and PCA (rank = k); 1000 group-bootstrap
resamples; n = 20 groups per split; object scope. Values are means over the 3 seeds, in percent.
Read through the Open OnDemand file API; no jobs were submitted.

Pairs: tr target_recolor, rc repeated_color, nr nonrepeated_recolor, cb color_binding_swap,
ps position_swap. `a > b` = IID mean > composition mean. `*` = the IID and composition 95% CIs are
disjoint in all three seeds.

## Reconstruction cosine `cos_recon`

| Method, layer | tr | rc | nr | cb | ps | mean drop |
|---|---|---|---|---|---|---|
| SAE L6  | 87.0>85.6 | 87.0>85.9 | 87.8>86.2 | 89.2>88.5 | 95.0>94.6 | 1.0 |
| SAE L13 | 85.4>84.0 | 86.4>85.5 | 86.2>85.0 | 87.9>87.4 | 94.4>93.7 | 0.9 |
| SAE L27 | 87.3>86.1 | 88.0>87.0 | 87.8>86.9 | 88.9>87.9* | 94.0>93.4* | 0.9 |
| PCA L6  | 50.5>48.1 | 52.2>51.3 | 50.9>49.4 | 49.0>49.0 | 64.6>62.7 | 1.3 |
| PCA L13 | 54.5>51.0 | 55.1>54.1 | 54.2>53.1 | 52.6>53.3 | 68.5>66.4* | 1.4 |
| PCA L27 | 66.7>64.9 | 68.0>66.7 | 67.1>65.1 | 65.3>64.3 | 75.7>74.5 | 1.5 |
| Random L6  | 15.1>14.5 | 15.7>15.3 | 15.3>14.8 | 16.4>16.3 | 21.6>21.1 | 0.4 |
| Random L13 | 15.0>14.4 | 16.0>15.7 | 15.1>14.7 | 16.3>16.0 | 21.5>20.7* | 0.5 |
| Random L27 | 17.1>16.7 | 18.1>18.0 | 17.2>16.9 | 18.3>18.1 | 23.4>23.0 | 0.3 |

## Fraction of change captured `frac_captured`

| Method, layer | tr | rc | nr | cb | ps | mean drop |
|---|---|---|---|---|---|---|
| SAE L6  | 79.5>78.3 | 80.1>78.4 | 81.5>79.6* | 81.8>80.9 | 90.2>89.1* | 1.4 |
| SAE L13 | 77.9>76.2 | 79.3>77.8* | 79.4>77.9 | 80.1>79.2 | 89.2>87.6* | 1.4 |
| SAE L27 | 80.1>78.5 | 81.5>79.9 | 81.5>79.9 | 82.1>80.4* | 89.0>87.3* | 1.6 |
| PCA L6  | 25.8>23.4 | 27.4>26.5 | 26.3>24.7 | 24.3>24.2 | 41.8>39.4 | 1.5 |
| PCA L13 | 30.0>26.5 | 30.5>29.5 | 29.7>28.5 | 28.0>28.6 | 46.9>44.2 | 1.6 |
| PCA L27 | 44.8>42.4 | 46.4>44.6 | 45.3>42.8 | 42.8>41.5 | 57.4>55.7 | 1.9 |
| Random L6  | 20.5>22.1 | 18.9>19.4 | 20.3>21.5 | 17.3>17.6 | 10.0>10.5 | -0.7 |
| Random L13 | 20.5>21.8 | 17.9>18.2 | 20.4>21.1 | 17.2>17.3 | 10.0>10.7* | -0.6 |
| Random L27 | 15.9>17.0 | 14.2>14.5 | 16.1>16.7 | 13.9>14.2 | 8.4>8.7* | -0.6 |

## Noise scale (cos_recon)

| Method | max seed-to-seed spread of the mean | max 95% CI half-width |
|---|---|---|
| SAE | 0.18 | 1.46 |
| PCA | 0.00 | 2.94 |
| Random SAE | 0.36 | 0.62 |

## Verdict

The claim "PCA drops more than the SAE from IID to composition" is not supported at this sample
size. In absolute points PCA's mean drop is only 0.3-0.5 larger than the SAE's (cos_recon 1.3-1.5
vs 0.9-1.0; frac_captured 1.5-1.9 vs 1.4-1.6), and the direction flips for color_binding_swap.
PCA's per-split CIs are wide (half-width up to about 3 points), so its IID and composition CIs
overlap in 29 of 30 cells. A rough independent-split estimate puts the 95% half-width of
"PCA drop minus SAE drop" at about 3-4 points, roughly ten times the observed gap. Seed variance
does not matter here: SAE seeds differ by at most 0.18 points, and PCA does not depend on the
seed at all (spread 0.00), so its three "seeds" are not independent replicates. The 20 groups
per split are the bottleneck. What does hold is SAE > PCA > random SAE on cos_recon in every
layer, split and pair, with clearly separated values (on frac_captured PCA and the random SAE
are close at L6 and L13), and a small but consistent SAE drop of about 1-1.5
points on composition. Testing the difference of drops properly needs a bootstrap of the
drop-difference itself, or more test groups.
