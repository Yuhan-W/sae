# Mode steering (Figure 7)

What happens to a directional edit when only its smoothest modes are kept (Section 5.2).

```sh
.venv/bin/python experiments/visual_binding/figures/mode-steering/prepare_data.py
WIDTH=1920 experiments/visual_binding/figures/render.sh mode-steering/mode-steering.html
```

- The fields in `axis-27.npz` come from [one L40S replay](https://modal.com/apps/cnwangyuhan/main/ap-JVi3BwrI7lOZQUGNnmvSsN) of scene `axis-27` using the original LLaVA weights and motion commands. All 48 displayed candidate logits match the archive exactly. To recollect, run `.venv/bin/modal run experiments/visual_binding/figures/mode-steering/collect_scene.py` from the repository root with the original inputs in `tmp/direct`. Answers and probabilities are the recorded results for this scene.
- The intervention matches centered norm within each row across the stacked heads. The maps sum centered score increments over heads in blocks 20–31 without renormalizing the sum. Each row uses one color scale (98th percentile of the full field). Style and score colors follow `../circuit-overview`.
- `axis-27` is a selected example. In 8 of the 48 scenes the unedited answer is correct, the rightward edit goes to the upper object with 4 modes, and it reaches the right object with 16 and all modes.
- Rings give the probability of the answer shown, from a softmax over the six color candidates' first tokens, not the whole vocabulary. For the rightward edit red rises from 4% to 11%, 44% and 56%.
- Panel a is one scene. Panel b pools both directions of an axis (96 commands) for the linear motion command at equal centered field norm. Dotted lines are donor score energy in the first k smoothness ranks, a different quantity measured on other images.

`paper.html` is generated for `reports/spatial-representations/draft.tex`: the same page with class `paper` (larger text, no outer margin).

```sh
cd experiments/visual_binding/figures
sed 's/<body>/<body class="paper">/' mode-steering/mode-steering.html > mode-steering/paper.html
WIDTH=1824 ./render.sh mode-steering/paper.html
cp mode-steering/paper.pdf ../../../reports/spatial-representations/figures/mode-steering.pdf
```
