# Q1: where does Qwen2-VL select "the object on the left"?

Date: 2026-11-30. Status: design, not yet run.

## Question

When Qwen2-VL-7B answers "What shape is on the left?", which residual-stream
states carry the *selection* of the queried object, as opposed to its *content*
(the shape itself)? Q1 asks where (token site) and when (layer) a donor scene's
selection can be transplanted into a receiver scene, and whether a sparse
component carries that transfer.

## Why this experiment

Q1 reuses infrastructure that already works:

- `experiments/visual_binding/patch.py` already runs last-token cross-scene
  interchange on position-shape questions, with labels that separate the
  receiver's original answer, a selection transfer, and the donor's answer.
- The recolor pilot (`recolor_transfer.py`) established matched visual-token
  interventions with an exact identity check at layers 6, 13 and 27.
- `model.Backend` provides hooks on `model.model.language_model.layers[l]`,
  last-token patches, and exact full-sequence candidate scoring.

Q1 adds two things: a site x layer sweep over text tokens, and a sparse
(SAE and PCA) analysis of the edit at the best site and layer.

## Hypothesis

The image precedes the question in the prompt, so the causal decoder cannot
select an object while reading image tokens: selection must be computed in the
text tokens, first at the position word ("left"/"right") and then at the final
prompt token.

Predicted final-token layer profile under the cross-query interchange:

- early layers transfer *selection*: the receiver answers its own right-hand
  shape D;
- late layers copy *content*: the receiver answers the donor's shape B;
- a middle band, if any, between these two regimes is the candidate selection
  component.

Position-word transfer is predicted only in early layers.

## Stimuli

Each group has four distinct shapes from the six in `dataset.SHAPES`:

- donor image: A on the left, B on the right; the donor is asked about the right;
- receiver image: C on the left, D on the right; the receiver is asked about
  the left.

Donor and receiver in a group share radius (from {0.105, 0.12, 0.135}) and
background (from the `dataset.py` set); colors are random from `dataset.COLORS`.
Images are rendered with `dataset.render()` at 448 x 448. Each question has two
phrasings (template 0: "What shape is on the {side}? Answer with one word.";
template 1: "Name the shape of the {side} object. Answer with one word.").

- 60 dev groups: used to choose the site, layers and sparse components.
- 60 test groups: the only numbers reported. Test (B, C, D) triples never occur
  in dev.

Generator: `python -m experiments.visual_binding.selection_pairs --output DIR
--dev-groups 60 --test-groups 60 --seed 20261130`.

## Outcome measures

Candidates are scored as full token sequences (summed log-probabilities, no
length normalization), using `Backend.score`:

- C = original (the receiver's correct answer),
- D = transfer (the receiver's other object, selected by the donor's query),
- B = content (the donor's answer).

- M_sel = logp(D) - logp(C)
- M_cont = logp(B) - logp(D)

Reported per condition, site and layer:

- change in M_sel and M_cont from the unpatched receiver;
- argmax outcome counts over all six shapes (C, D, B, A, other);
- 95% group-bootstrap confidence intervals with 1000 resamples over groups.

Exclusions: groups where the unpatched donor or the unpatched receiver answers
incorrectly (per template). Excluded counts are reported.

## Interventions and predictions

Sites: (a) the position-word token, located by token ids in the prompt and
found exactly once; (b) the final prompt token. Layers 0, 3, ..., 27.

| Condition | Write | Prediction |
| --- | --- | --- |
| cross_query (main) | donor state (asked "right") into the receiver (asked "left") at the same site and layer | early: M_sel up (answers D); late: M_cont up (answers B) |
| same_query | donor image asked "left", written into the receiver | no selection change; a late shift toward A shows content copying |
| identity | receiver's own state written back | exact no-op |
| random_matched | random vector with the norm of the cross_query edit, seeded | no systematic change |
| swapped_site | donor position-word state into the receiver's final token, and donor final token into the receiver's position word | weak or no effect |

## Phase B: sparse analysis

At the (site, layer) chosen on dev, compare edits of equal norm:

1. raw edit h_d - h_r;
2. SAE-decoded edit D[z(h_d) - z(h_r)];
3. top-k SAE latents, ranked on dev;
4. PCA top-k of the edit, fit on dev;
5. random k-dimensional subspaces;

with k in {1, 4, 16, 64}. SAEs: TopK, width 4096, k = 32, trained on
text-token residuals at the chosen layer from separate training scenes, three
seeds. The existing image-token SAEs are used only as a sanity check.

## Compute

- Phase A: under 1 GPU-hour (smoke run: 4 groups, 2 layers, about 0.25 h).
- Phase B: about 3-4 GPU-hours.
- Cap: 8 GPU-hours in total.

## Decision rule

- Selection transfer at a (site, layer): the test median change in M_sel is
  > 0 with a 95% CI excluding 0, the control conditions' CIs include 0, and the
  identity condition is exact.
- A sparse method carries the component if it reaches >= 80% of the raw M_sel
  shift at its budget k, consistently across the three SAE seeds.

## Limitations

- Synthetic two-object scenes with six shapes and fixed left/right slots.
- One model (Qwen2-VL-7B-Instruct) and two prompt phrasings.
- Layer and component choices are made on dev; test results are the only
  confirmatory numbers.
