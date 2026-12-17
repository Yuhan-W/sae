# Q4 Phase 0c amendment: decision-relevant interval selection and gate power

> Historical proposal only. This revision was never adopted. See the [subsequent development calibration](../results/2026-12-09-q4-phase0c-dev.md) for the measured floors. The placeholder run cannot release a test.

Status: proposed 2026-12-14, revision 2 after the strong-model audit of revision 1
(five blockers in the first proposal). Amends the "Coverage before
opening tests" rule and the Phase 0c interval paragraphs of the [Q4 design](2026-12-07-q4-affordance.md). Both test
splits remain sealed and unscored. No dev probe result has been downloaded, so the four position floors are
unknown when this amendment is written. The reach floors and the dev reach preview are known: AUC 0.531 against
floor 0.549, radial slope +0.014 and arm slope −0.007 (`runs/q4_affordance/phase0c/reach_dev_preview.json`). This
amendment changes neither floors, estimands, nor the Phase 2 branch rule.

**Disclosure.** This amendment was written after the frozen audit selected the Hoeffding fallback for all seven
statistics. It is outcome-informed with respect to that simulation, though not with respect to any test data
or position floor. The results note will report both the original and the amended selections.

## Problem

The frozen audit (`runs/q4_affordance/phase0c/coverage/coverage0c.md`, seed 20261213, 10,000 pseudo-tests per
split and scenario) required two-sided Student-jackknife coverage of at least 0.94 and otherwise froze Hoeffding.
It selected Hoeffding for all seven statistics. Under Hoeffding the gates are practically unattainable:

| Statistic (test_iid) | Hoeffding half-width | Best-case lower bound | Floor | Observed value needed to pass |
|---|---:|---:|---:|---|
| reach AUC | 0.396 | 0.604 | 0.549 | above 0.945 |
| reach slope, radial / arm | 7.01 | 12.99 | 0.005 / 0.006 | above about 7.02 (dev: +0.014 / −0.007) |
| base-half AUC | 0.496 | 0.504 | pending, at least 0.5 | above floor + 0.496 (above 0.996 at floor 0.5) |
| pin-relative AUC | 0.496 | 0.504 | pending, at least 0.5 | above floor + 0.496 (above 0.996 at floor 0.5) |

Strictly, these gates are not impossible: base-half and pin-relative could pass with near-perfect discrimination
if their floors fall below 0.504, and reach could pass above 0.945. For a model whose dev reach AUC is 0.531, the
Hoeffding gates cannot distinguish weak real signal from none.

The Student undercoverage that triggered the fallback lies away from the decision region. Minimum two-sided
Student coverage over both splits and the six noise/stress scenarios, by signal gain:

| Statistic | Gain 0 | Gain 0.5 | Gain 1 |
|---|---:|---:|---:|
| reach AUC | 0.970 | 0.955 | 0.932 |
| reach slope radial / arm | 0.950 / 0.952 | 0.950 / 0.950 | 0.935 / 0.935 |
| button-half / vertical | 0.948 / 0.947 | 0.938 / 0.937 | 0.852 / 0.855 |
| base-half / pin-relative | 0.947 / 0.958 | 0.920 / 0.920 | 0.825 / 0.789 |

Every value below 0.94 occurs at gain 0.5 or 1, mostly under lognormal or t3 noise, where AUC targets are
0.77–0.93, well above any plausible floor. The frozen two-sided results cannot show which tail missed. Every
Phase 0c gate uses only the lower endpoint, so only lower-tail misses can produce a false pass.

## Amendment

1. **Composite procedure audited as used.** The interval for a gate statistic is the Student jackknife
   (`gate0c._student_interval`), with half-width multiplied by \(\kappa \ge 1\) (item 4). When that interval is
   unavailable for a draw (a cell with fewer than two groups, a non-finite replicate, or zero variance), the
   procedure uses the Hoeffding interval for that draw. The coverage audit evaluates exactly this composite,
   and `gate0c` applies the same composite on test, reading method and \(\kappa\) from the frozen audit output
   (refusing to decide if they are missing or their hash differs). An unavailable interval no longer counts as
   a miss; it is replaced as the gate would replace it.
2. **Decision-relevant criterion.** For each statistic, split and scenario, the audit reports lower one-sided
   coverage \(P(L \le \theta)\) for the composite lower endpoint \(L\) and the simulated target \(\theta\). The
   rule requires lower coverage of at least 0.97 in every split and scenario. This differs from the original
   rule and neither implies the other: the original capped total two-sided misses at 6%, and so allowed up to
   6% in the lower tail alone; the new rule caps the lower tail at 3% (nominal 2.5%, so up to 20% relative
   excess) and no longer constrains the upper tail, which no Phase 0c decision uses. Two-sided and upper
   coverage stay in the report as descriptions. Phase 1/2 tolerance gates use upper endpoints and will need the
   mirror rule in their own audits; this amendment covers Phase 0c only.
3. **Scenario grid, frozen now.** Gains 0, 0.1, 0.2, 0.3, 0.5 and 1, each with the six existing noise/stress
   scenarios (ordinary Gaussian, t3, lognormal, reversals, largest margin, rounded): 36 scenarios per split.
   The added low gains place targets near the floors (gain 0 gives AUC 0.50; gain 0.5 gives 0.67–0.81).
   There is no bisection, so no monotonicity or reachability assumption is needed. Targets use 16,384
   independent layouts per scenario (IID base-half target SE about 0.0007, against 0.00195 now), computed
   once and shared by all seeds below. Because `_draw` generates all statistics from one draw, every
   statistic sees every gain. Coverage claims are limited to the evaluated grid. In the freeze run only, gains
   0, 0.05, …, 0.5 under ordinary Gaussian noise are added for reporting: for each statistic, the false-pass
   rate at the largest grid gain whose target is at or below the certified floor. These rows are reported and
   are not used to select methods.
4. **Seeds and the \(\kappa\) policy, frozen now.** All runs use 10,000 pseudo-tests per split and scenario.
   - Screening, seed 20261214, \(\kappa = 1\). A statistic meeting item 2 in every scenario proceeds to
     validation with \(\kappa = 1\).
   - Otherwise calibration, seed 20261215: the smallest \(\kappa\) on the grid 1.05, 1.10, …, 2.00 meeting item 2.
     If none does, the statistic takes Hoeffding.
   - Validation, seed 20261216, once, for the chosen \(\kappa\): pass if every split and scenario has lower
     coverage at least 0.97 (point estimate). A statistic that fails validation takes Hoeffding. There is no
     second calibration or validation.
   - A Hoeffding statistic whose best case cannot pass is "unresolved at planned precision", as before.
5. **Floors.** Placeholder runs use the reach preview floors and 0.5 for the position statistics, and are
   labeled "placeholder" in their output. The freeze run uses the certified dev floors from
   `calibration/phase0c_dev.json` (`floors_calibrated: true`) and records their `floors_id`. Validation and the
   power table below are computed in the freeze run; test release requires a freeze run.
6. **Power, marginal and joint.** Under the frozen methods, report for every split and scenario the
   probability that each lower endpoint exceeds its floor, and the probability that each composite gate passes
   on the same draw: the reach gate (AUC and both family slopes above their floors, and every aligned template
   slope positive, as in `gate0c`) and the horizontal gate (dot-half and base-half). Pin-relative and vertical
   are reported separately, as now. At gains whose target is at or below the floor, this probability is a
   false-pass rate and is labeled as such. Keep the best-case endpoint column. A gate whose joint power at gain
   0.5, ordinary Gaussian, is below 0.8 is flagged "underpowered at planned precision". This is a report, not
   a gate change.
7. **Test extension (owner decision, not automatic).** For a flagged horizontal-gate component on test_iid,
   the report states the smallest number of additional groups per cell, in steps of four to preserve the
   generator's four-replicate balance, up to eight extra per cell, that brings its joint gain-0.5 power to 0.8 in
   simulation. If the gain-0.5 target is at or below the floor, or eight extra groups per cell do not reach
   0.8, the report states "unreachable by extension".
   Adding groups requires the owner's approval and a design revision before any test scoring.

## What does not change

Floors and their calibration, estimands, eligibility, clipping, order pairing, the conditional nulls, gate
composition, the separate pin-relative report, and the Phase 2 branch rule. The frozen `coverage/` output stays
in place as the record of the original rule.

## Risks and controls

- **Outcome-informed change.** Disclosed above. The grid, seeds, thresholds and \(\kappa\) policy are frozen in
  this document before any rerun, and the single validation run cannot be repeated.
- **Weaker lower tail than nominal.** Lower coverage of 0.97 permits up to 3% false passes per statistic at
  the boundary. The joint power table reports realized false-pass rates of the composite gates directly.
- **Target error.** Targets are computed at 16,384 layouts instead of the design's million; the report gives
  target Monte Carlo SE next to each coverage value.

## Implementation

`experiments/affordance/coverage0c.py`: composite interval with Hoeffding substitution, lower/upper/two-sided
coverage, the frozen grid and seeds, the \(\kappa\) ladder, the placeholder/freeze distinction, and marginal and
joint power with false-pass labels. `experiments/affordance/gate0c.py`: test decisions read method and \(\kappa\)
from the frozen audit and apply the same composite. Tests cover: the composite substitution on a zero-variance
draw; one-sided coverage on synthetic intervals with known misses; \(\kappa\) selection and the
validation-failure path to Hoeffding; joint-gate power equal to the product for independent synthetic
components and to the marginal for identical ones; and refusal when the frozen method file is missing or its
hash differs. CPU only. Outputs go to `runs/q4_affordance/phase0c/coverage_v2/`.
