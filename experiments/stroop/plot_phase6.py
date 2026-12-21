"""Publication figure generator for Q2 Phase 6 Bundle 1 (C1 + C2 + B2)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.visual_binding.common import read_json

COLORS = {"qwen2": "#2563eb", "qwen25": "#d97706", "idefics3": "#059669"}
LABELS = {"qwen2": "Qwen2-VL", "qwen25": "Qwen2.5-VL", "idefics3": "Idefics3-8B"}


def _err(entry):
    est = entry["estimate"]
    lo, hi = entry["ci95"]
    return est, [[max(0.0, est - lo)], [max(0.0, hi - est)]]


def plot(summary_path, output_dir):
    s = read_json(summary_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = s["models"]
    qwen_models = [m for m in ("qwen2", "qwen25") if m in models]
    all_models = [m for m in ("qwen2", "qwen25", "idefics3") if m in models]

    fig = plt.figure(figsize=(10.6, 8.2), dpi=220)
    gs = fig.add_gridspec(3, 2, hspace=0.46, wspace=0.26)

    # Panel A1: C1 Reciprocal word_8 vis_ov vs text_ov vs random (last scope)
    ax = fig.add_subplot(gs[0, 0])
    conds = [
        ("Rollback\nvis_ov", "C1/rollback/last/word_8/vis_ov", "raw"),
        ("Rollback\ntext_ov", "C1/rollback/last/word_8/text_ov", "raw"),
        ("Rollback\nrnd5", "C1/rollback/last/word_8/vis_ov", "rnd5_mean"),
        ("Forward\nvis_ov", "C1/forward/last/word_8/vis_ov", "raw"),
        ("Forward\ntext_ov", "C1/forward/last/word_8/text_ov", "raw"),
        ("Forward\nrnd5", "C1/forward/last/word_8/vis_ov", "rnd5_mean"),
    ]
    xs = np.arange(len(conds))
    offsets = np.linspace(-0.22, 0.22, max(1, len(all_models)))
    for idx, m in enumerate(all_models):
        c1 = models[m]["C1"]["conditions"]
        for i, (_, key, field) in enumerate(conds):
            if key not in c1 or field not in c1[key]:
                continue
            est, yerr = _err(c1[key][field])
            ax.errorbar(xs[i] + offsets[idx], est, yerr=yerr, fmt="o", markersize=4.5,
                        color=COLORS[m], capsize=2.5, label=LABELS[m] if i == 0 else None)
    ax.axhline(0, color="#94a3b8", lw=0.8, ls="--")
    ax.set_xticks(xs); ax.set_xticklabels([c[0] for c in conds], fontsize=7.5)
    ax.set_ylabel("Oriented margin shift (nats)", fontsize=8)
    ax.set_title("A1. C1 Reciprocal word_8 edits (P_def <-> U_hard, last)", fontsize=8.8, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.2, loc="best")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel A2: C1 Mid-layer 19-21 forward gain & live self-baseline clamping
    ax = fig.add_subplot(gs[0, 1])
    if qwen_models:
        cats = [("last\nUnclamped", "last", "unclamped"),
                ("last\nClamp word_8", "last", "clamped"),
                ("last\nRandom clamp", "last", "random_clamped"),
                ("suffix\nUnclamped", "suffix", "unclamped"),
                ("suffix\nClamp word_8", "suffix", "clamped"),
                ("suffix\nRandom clamp", "suffix", "random_clamped")]
        xs = np.arange(len(cats))
        offs = np.linspace(-0.15, 0.15, len(qwen_models))
        for idx, m in enumerate(qwen_models):
            cl = models[m]["C1"]["clamping"]
            for i, (_, sc, fld) in enumerate(cats):
                est, yerr = _err(cl[f"forward/{sc}/19-21"][fld])
                ax.errorbar(xs[i] + offs[idx], est, yerr=yerr, fmt="s", markersize=4.5,
                            color=COLORS[m], capsize=2.5, label=LABELS[m] if i == 0 else None)
        ax.axhline(0, color="#94a3b8", lw=0.8, ls="--")
        ax.set_xticks(xs); ax.set_xticklabels([c[0] for c in cats], fontsize=7.4)
        ax.set_ylabel("Forward margin gain (nats)", fontsize=8)
        ax.legend(frameon=False, fontsize=7.2)
    ax.set_title("A2. C1 Forward L19-21 prompt defense + live word_8 clamp", fontsize=8.8, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel B1 & B2: C2 Controlled 2x4 v_vis factorial + vis_ov(last) on D1 & D3 (U_hard)
    for col, (task, title) in enumerate([("D1", "B1. C2 D1 Absent-word induction (B->C, U_hard)"),
                                         ("D3", "B2. C2 D3 Neutral rescue (B->N, U_hard)")]):
        ax = fig.add_subplot(gs[1, col])
        if qwen_models:
            ks = [("k=8", "word_8"), ("k=16", "word_16"), ("k=32", "word_32"), ("All 252", "all_19_27")]
            xs = np.arange(len(ks))
            for m in qwen_models:
                c2 = models[m]["C2"]["conditions"]
                for style, ls, marker, scope, mode, tag in (
                    (COLORS[m], "-", "o", "last", "v_vis", f"{LABELS[m]} v_vis(last)"),
                    (COLORS[m], "--", "^", "post", "v_vis", f"{LABELS[m]} v_vis(post)"),
                    (COLORS[m], ":", "s", "last", "vis_ov", f"{LABELS[m]} vis_ov(last)"),
                ):
                    ys = [c2[f"C2/{task}/U_hard/{scope}/{hn}/{mode}"]["delta_target_margin"]["estimate"]
                          for _, hn in ks]
                    ax.plot(xs, ys, ls=ls, marker=marker, ms=4.2, color=style, lw=1.4, label=tag)
            ax.axhline(0, color="#94a3b8", lw=0.8, ls="--")
            ax.set_xticks(xs); ax.set_xticklabels([k[0] for k in ks], fontsize=7.8)
            ax.set_ylabel("Target margin shift $\\Delta m_y$ (nats)", fontsize=8)
            ax.legend(frameon=False, fontsize=6.4, ncol=2, loc="best")
        ax.set_title(title, fontsize=8.8, fontweight="bold")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel C1 & C2: B2 Shared-6 vs Spec-2 vs Other-spec-2 vs Full-8 on P_def neutral & U_hard neutral
    for col, (tmpl, title) in enumerate([("P_def", "C1. B2 Neutral suppression-reversal on P_def (H5)"),
                                         ("U_hard", "C2. B2 Neutral suppression-reversal on U_hard")]):
        ax = fig.add_subplot(gs[2, col])
        if qwen_models:
            arms = [("Shared 6", "shared_6"), ("Spec 2", "spec_2"), ("Other spec 2", "other_spec_2"),
                    ("Full 8", "full_8"), ("Cond S|P", "cond_shared_given_spec"), ("Cond P|S", "cond_spec_given_shared")]
            xs = np.arange(len(arms))
            offs = np.linspace(-0.15, 0.15, len(qwen_models))
            for idx, m in enumerate(qwen_models):
                part = models[m]["B2"]["partitions"][f"neutral/{tmpl}"]
                for i, (_, key) in enumerate(arms):
                    est, yerr = _err(part[key])
                    ax.errorbar(xs[i] + offs[idx], est, yerr=yerr, fmt="o", markersize=4.5,
                                color=COLORS[m], capsize=2.5, label=LABELS[m] if i == 0 else None)
            ax.axhline(0, color="#94a3b8", lw=0.8, ls="--")
            ax.set_xticks(xs); ax.set_xticklabels([a[0] for a in arms], fontsize=7.5)
            ax.set_ylabel("Rebound $-\\Delta M_{\\mathrm{iw}}$ (nats)", fontsize=8)
            ax.legend(frameon=False, fontsize=7.2)
        ax.set_title(title, fontsize=8.8, fontweight="bold")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.subplots_adjust(left=0.07, right=0.98, top=0.94, bottom=0.06)
    fig.savefig(out / "fig8_phase6_bundle1.pdf")
    fig.savefig(out / "fig8_phase6_bundle1.png", dpi=220)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    plot(args.summary, args.output)


if __name__ == "__main__":
    main()
