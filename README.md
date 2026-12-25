# How Do Multimodal Language Models Represent Visual Change?

We change one aspect of a scene, trace how the change affects a model's internal representations, and test whether intervening on those representations changes its answer. Our experiments ask which effects transfer across images and which depend on the object, its surroundings, or the question.

## Spatial Representations in Multimodal Attention

*Geometry, Functional Alignment, and Causal Interventions*

[Read the paper (PDF)](reports/spatial-representations/draft.pdf)

When a model answers “What color is the star?”, how does it know where to look? We move the star across 81 positions and record the language query at each step. We then apply those queries to the visual keys of a different image that contains no star. The resulting **spatial response kernel** shows how each patch's attention score changes as the target moves in the original scene.

![Figure 1. Queries recorded as a star moves select different objects in a second scene. Combining horizontal and vertical query shifts redirects the answer from the red cube to the green pyramid. Changing the question produces a similar attention shift.](docs/assets/spatial-representations-overview.png)

**What can the queries address?** In Qwen2-VL and LLaVA-1.5, four functions of target position capture roughly 90–95% of the score variation. These functions describe a gradient and a curvature along each axis. They remain stable when we switch from synthetic scenes to photographs, even as individual patch responses change. In controlled scenes, combining query shifts learned from horizontal and vertical motion redirects answers to unseen diagonal targets.

**Does the model use this geometry on its own?** We compare pairs of COCO photographs showing the same object categories in opposite spatial arrangements. We use synthetic motion alone to fit a predictor of attention shifts. Giving it the true layout instead of the reversed one improves its predictions in 49 of 50 pairs for Qwen2-VL and all 50 for LLaVA-1.5. Although the advantage is consistent, object positions explain only part of the observed attention change.

## Reproducibility

The [paper reproduction guide](reports/spatial-representations/REPRODUCIBILITY.md) links each core claim to its key result and the experiment page that supports it.

**Run the local visual binding tests** with Python 3.12 and a compatible PyTorch and torchvision pair. See the [environment notes](experiments/visual_binding/README.md#local-setup-and-tests) for details.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/visual_binding/requirements.txt
python -m pytest -q experiments/visual_binding/tests
```

**Reproduce an experiment** by following the instructions in its [experiment record](experiments/visual_binding/results/). The repository includes summaries, trial records, plots, and selected arrays. Some analyses require cached activations or other [local artifacts](experiments/visual_binding/results/local-artifacts.sha256). Regenerating model captures can require GPU access and [remote storage on Modal](experiments/visual_binding/MODAL.md).

## Other research directions

- [Stroop interference](experiments/stroop/README.md) studies when a competing word interferes with naming its ink color.
- [Visual affordances](experiments/affordance_v2/README.md) test whether a model combines arm length and button distance to judge reachability.
- [Sparse autoencoder analysis](experiments/sae_analysis/README.md) compares the effects of paired image edits in activations, sparse codes, and reconstructions. The pipeline has been tested on synthetic data.
- [Toy models of superposition](experiments/superposition/README.md) provide a controlled baseline for studying how features share dimensions. We reproduced the main sparsity result and found that the [phase diagram](experiments/superposition/COMPARISON.md) was sensitive to initialization.


