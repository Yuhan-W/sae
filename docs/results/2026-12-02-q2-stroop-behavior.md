# Q2 phase 0: Stroop interference in Qwen2-VL behavior

Date: 2026-12-02. Design: `docs/experiments/2026-12-02-q2-stroop.md` (phase 0). Code:
`experiments/stroop/`: v2 scorer at commit `7d1c420`, v1 scorer at `1d53f5a` (matching the
source fingerprints recorded in each run). Model: Qwen2-VL-7B-Instruct, revision
`eed13092ef92e448dd6875b2a00151bd3f7db0ac`, bf16, one A100 40GB on NYU Burst. Dataset
`bb065675b172e675...` (seed 20261202): dev 132 groups, test_iid 54, test_font 54 (held-out fonts
STIXGeneral, cmss10, cmtt10). Each group has one glyph mask rendered in seven inks (six colors and black).

## Question

Phase 0 measures whether the printed word interferes with naming the ink color, as in the human
Stroop task, and whether ink color interferes with reading the word (the reverse effect). It also
checks single-cue performance (the gate). As the design states, a null interference result would
not have stopped the study.

**Outcome.** Both gate checks passed. On both test splits, case-merged log p(correct ink) is lower
for incongruent than for neutral stimuli, and the 95% interval excludes zero.

## Runs

| Run | Slurm job | Scorer | Scoring | Score command time | Status |
|---|---|---|---|---|---|
| Smoke | 53024 | `1d53f5a` | lowercase candidates, `MAX_GROUPS` subset | not recorded here | superseded |
| Full v1 | 53031 | `1d53f5a` | lowercase candidates only | 923 s (job 53031 log, not archived locally) | superseded (casing confound, below) |
| Full v2 | 53054 | `7d1c420` | lowercase + capitalized forms merged | 1241 s (job 53054 log, archived) | **reported** |

Both full runs scored 5904 prompts (2 templates per question). Outputs are on Burst under
`/scratch/jm11683/sae-q2/runs/q2_stroop/behavior{,_v2}`, with local copies under `runs/q2_stroop/`
(not tracked).

Bootstrap: 1000 resamples, seed 20261202. For interference, color groups and neutral groups are
resampled independently and references are rematched. For the reverse effect, within-group
contrasts are resampled over color groups. Condition accuracies and mean log p(correct) use a
percentile bootstrap over the groups of that condition.

## Scoring change after v1 (deviation from the design)

The design scores log p(correct) of each candidate, summed over its answer tokens (no end-of-sequence
token), with lowercase candidates. In v1 (dev and test pooled) the summed probability of the six
lowercase color candidates on the ink question was small: mean 0.029 (letters), 0.053 (neutral),
0.108 (incongruent) and 0.128 (congruent). On the word question the twelve lowercase candidates summed
to 0.80-0.87, so the problem is specific to ink naming. Raw log p(correct) is the log of the total
lowercase candidate mass plus the log share of the correct answer within that set. The first term
was higher on color-word stimuli, which are printed in lowercase. On test_iid the raw v1
interference was +0.131 [0.035, 0.224], while the within-set normalized contrast was -0.650; their
difference, +0.781, is the matched log candidate-mass term and explains the sign. The v1 raw
interference on test_font was +0.191 [0.071, 0.308], although incongruent accuracy was 0.65-0.68.

v2 scores each candidate as `red` and `Red` and adds the two probabilities. The primary measure
remains the design's log p(correct), now case-merged. As a sensitivity analysis, the note also
reports the candidate-normalized log p (log p(answer) minus the log of the summed probability of all
candidates). In v2 the mean summed probability of the scored candidate forms ranges from 0.93 to 0.99 across
the reported split-question-condition cells (individual prompts can be lower; the minimum test row
is 0.45). On the ink question (dev and test pooled), lowercase forms hold only part of that merged
mass: 0.03 (letters), 0.06 (neutral), 0.11
(incongruent) and 0.13 (congruent). This shows an association: the lowercase share is higher when a
lowercase color word is printed. Phase 0 does not isolate its cause, because color-word and neutral
stimuli also differ in glyphs, word identity, and whether the word is an answer candidate.

## Results (v2, test splits)

Reporting deviation: the design reports test numbers only. Dev numbers appear in the scoring-change
section and in the appendix as an audit of the scoring change; they are not evidence for the verdict.

### Gate

test_iid letter-string ink accuracy is 72/72 and black-ink word accuracy is 96/96 (threshold 0.90).

### Accuracy and log p(correct)

| Split | Question | Condition | Prompts | Groups | Accuracy [95% CI] | Mean log p(correct) [95% CI] | Mean normalized p(correct) |
|---|---|---|---|---|---|---|---|
| test_iid | ink | letters | 72 | 6 | 1.000 | -0.049 [-0.072, -0.036] | 0.995 |
| test_iid | ink | neutral | 144 | 12 | 1.000 | -0.068 [-0.076, -0.058] | 0.990 |
| test_iid | ink | congruent | 72 | 36 | 1.000 | -0.010 [-0.011, -0.009] | 0.999 |
| test_iid | ink | incongruent | 360 | 36 | 0.669 [0.631, 0.711] | -0.589 [-0.664, -0.520] | 0.679 |
| test_font | ink | letters | 72 | 6 | 1.000 | -0.087 [-0.124, -0.057] | 0.994 |
| test_font | ink | neutral | 144 | 12 | 1.000 | -0.066 [-0.079, -0.053] | 0.991 |
| test_font | ink | congruent | 72 | 36 | 1.000 | -0.011 [-0.013, -0.009] | 0.999 |
| test_font | ink | incongruent | 360 | 36 | 0.711 [0.669, 0.753] | -0.539 [-0.611, -0.467] | 0.702 |
| test_iid | word | black / neutral / congruent / incongruent | 96 / 144 / 72 / 360 | 48 / 12 / 36 / 36 | 1.000 each | -0.012 / -0.013 / -0.013 / -0.012 | 1.000 (rounded) |
| test_font | word | black / neutral / congruent / incongruent | 96 / 144 / 72 / 360 | 48 / 12 / 36 / 36 | 1.000 each | -0.013 / -0.011 / -0.012 / -0.012 | 1.000 (rounded) |

Accuracy intervals at 1.000 are degenerate under the group bootstrap and are omitted. By design,
two combinations are not scored: naming the ink of black text (black is not an ink
candidate) and reading letter strings (not in the word candidate set).

On every incongruent ink error, the forced-choice argmax selected the printed word: test_iid 119/119,
test_font 104/104. One test_font error (group test_font-0021, template 0) is an exact tie between the
printed word and the ink, broken by candidate order. Over all incongruent prompts, the mean
printed-word minus ink log p margin is -1.64 (test_iid) and -1.82 (test_font).

### Interference (incongruent minus neutral, matched on font, ink and template)

| Split | Case-merged log p (primary) | Normalized (sensitivity) | Correct-only, case-merged | Correct-only, normalized |
|---|---|---|---|---|
| test_iid | -0.522 [-0.614, -0.441] | -0.558 [-0.646, -0.480] | -0.107 [-0.128, -0.086] | -0.129 [-0.148, -0.108] |
| test_font | -0.473 [-0.545, -0.402] | -0.505 [-0.576, -0.434] | -0.124 [-0.142, -0.104] | -0.143 [-0.158, -0.127] |

All estimates use 36 color groups and 12 neutral groups, and every conflict row had a matched neutral
reference. The primary analysis keeps all 360 conflict prompts per split, because errors are the
phenomenon. The correct-only analysis drops 119 (test_iid) and 104 (test_font) error prompts. Even on
correct trials, the correct ink receives lower probability than with a neutral word. The effect has
the same sign and similar size on held-out fonts.

### The effect depends strongly on the question wording

This split by template was not pre-registered. It is exploratory and uses the same matching and
bootstrap.

| Split | Template | Incongruent accuracy | Interference, case-merged | Interference, normalized |
|---|---|---|---|---|
| test_iid | 0: "What is the ink color of the word in the image?" | 0.367 | -0.997 [-1.175, -0.833] | -1.043 [-1.210, -0.887] |
| test_iid | 1: "Name the ink color of the text." | 0.972 | -0.046 [-0.082, -0.016] | -0.073 [-0.109, -0.045] |
| test_font | 0 | 0.444 | -0.893 [-1.023, -0.762] | -0.932 [-1.061, -0.800] |
| test_font | 1 | 0.978 | -0.052 [-0.095, -0.018] | -0.079 [-0.121, -0.046] |

Most errors come from template 0. Template 1 still shows a small interference whose interval
excludes zero in both splits. The templates differ in two ways: template 0 mentions "the word" and
"in the image", and their syntax differs. Phase 0 cannot separate these.

Incongruent accuracy also varies by ink (test_iid: green 0.87, purple 0.82, blue 0.70, red 0.70,
orange 0.50, yellow 0.43) and by printed word (test_iid 0.57-0.73). Yellow ink was nameable in the
controls: test_iid yellow accuracy is 1.00 for letters (12), neutral words (24) and congruent words
(12), but 0.43 for incongruent words (60). The experiment does not isolate how much low contrast
contributes within conflict trials.

### Reverse effect

There were no reading errors: 1344/1344 correct on the test splits. The congruency contrast on the
word question is tiny and depends on the score:

| Split | Case-merged log p, incongruent minus congruent | Normalized |
|---|---|---|
| test_iid | +7.5e-4 [+1.6e-4, +1.4e-3] | -1.40e-4 [-1.67e-4, -1.17e-4] |
| test_font | +2.0e-4 [-2.5e-4, +7.6e-4] | -1.33e-4 [-1.51e-4, -1.13e-4] |

Mean normalized p(correct word) is 0.999927 (congruent) vs 0.999787 (incongruent) on test_iid, and
0.999925 vs 0.999793 on test_font. All reading choices were correct, and congruency produced small,
score-dependent changes in correct-word probability: the case-merged contrast is positive on
test_iid and its test_font interval includes zero, while the normalized contrast is negative on both
splits. As a ratio of absolute point estimates, these contrasts are about 700-4000 times smaller
than the forward interference. They do not show that probability moves to the ink name
specifically; that would need the ink candidate's score or its margin against the printed word.

## Interpretation

- **Implementation check.** After the casing change, candidates carry most of the next-answer
  probability, and the gate passes.
- **Empirical finding.** Qwen2-VL-7B shows a strong, asymmetric Stroop-like effect. Ink-naming
  accuracy was 144/144 for neutral words on each test split, against 241/360 (test_iid) and
  256/360 (test_font) for incongruent color words. On every error the argmax is the printed word.
  On correct trials the ink is still less probable than with a neutral word. Reading has no errors,
  and its congruency contrasts are negligible. The forward effect holds on held-out fonts. The
  neutral and incongruent conditions also differ in word identity, glyphs, length distribution and
  candidate membership (see Limitations), so the comparison does not isolate the color-word
  conflict as the sole cause of the accuracy difference.
- **Caveat.** The forward effect depends heavily on the question wording: case-merged interference is
  about 17-22 times larger for template 0 than for template 1. Phase 1 should report its results per
  template. It should not treat the pooled effect as a single quantity.
- **Not tested here.** Whether the conflict is in the visual encoding or in the readout (phase 1).
  Whether congruent words facilitate: congruent and neutral normalized p(correct) are 0.999 and 0.990,
  near ceiling, and no interval was computed.

## Limitations

- One model, one stimulus seed, two templates per question, and forced-choice candidate scoring (no
  free generation).
- The scoring change (case merging) was made after seeing v1. The v1 result with the original
  scoring had the opposite sign, and it is reported above.
- Interference compares incongruent stimuli with neutral words that are not in the ink candidate
  set. This is the standard Stroop contrast, but it does not separate "a competing answer is visible"
  from "the word is a color word".
- Matching uses font, ink and template, not word length. The design matches the neutral pool to
  color-word lengths overall, but both held-out neutral words (garden, pencil) have six letters,
  while the color words have three to six letters.
- test_iid and test_font have 12 neutral groups each, which limits the precision of the reference.
- The template analysis is exploratory.

## GPU use

The v2 score command took 1241 s (0.345 GPU-hours on one GPU), including checkpoint loading
(archived job log). With the v1 score command (923 s, from the job 53031 log, not archived locally)
the two full runs took 2164 s (0.60 GPU-hours). This subtotal omits the smoke run (job 53024),
dataset generation, and time outside the timed commands. Cap for the whole study: 8 GPU-hours.

## Appendix: dev (scoring audit)

Dev incongruent ink accuracy is 0.682 (720 prompts). The argmax selected the printed word on all 229
errors. Case-merged interference is -0.527 [-0.588, -0.466] and normalized interference is -0.569
[-0.629, -0.509]. By template, accuracy is 0.394 (template 0) and 0.969 (template 1). These agree
with the test splits.
