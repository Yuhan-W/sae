"""Programmatically generate LaTeX macros and booktabs tables from archived Q2 JSON summaries."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "stroop" / "results"
OUT = Path(__file__).resolve().parent / "generated"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def scalar(x):
    return x["estimate"] if isinstance(x, dict) and "estimate" in x else x


def fmt_num(val: float | None, decimals: int = 2, signed: bool = False) -> str:
    val = scalar(val)
    if val is None:
        return "--"
    spec = f"{{:{'+' if signed else ''}.{decimals}f}}"
    s = spec.format(val)
    if s.startswith("-"):
        return f"$-${s[1:]}"
    if signed and s.startswith("+"):
        return f"$+${s[1:]}"
    return s


def fmt_pct(val: float | None, decimals: int = 1, signed: bool = False) -> str:
    val = scalar(val)
    if val is None:
        return "--"
    return fmt_num(val * 100.0, decimals=decimals, signed=signed) + r"\%"


def fmt_ci(ci: list[float] | None, decimals: int = 2, signed: bool = False) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "[--, --]"
    return f"[{fmt_num(ci[0], decimals, signed)}, {fmt_num(ci[1], decimals, signed)}]"


def fmt_p(p: float | None) -> str:
    p = scalar(p)
    if p is None:
        return "--"
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def fmt_est(cell: dict | None, decimals: int = 2, signed: bool = True, with_ci: bool = False) -> str:
    if not cell or scalar(cell) is None:
        return "--"
    base = fmt_num(scalar(cell), decimals=decimals, signed=signed)
    if with_ci and isinstance(cell, dict) and cell.get("ci95"):
        return f"{base} {fmt_ci(cell['ci95'], decimals=decimals, signed=signed)}"
    return base


def fmt_rate_count(k: int | None, n: int | None, show_pct: bool = True) -> str:
    if k is None or n is None:
        return "--"
    if not show_pct or n == 0:
        return f"{k}/{n}"
    return f"{k}/{n} ({100.0 * k / n:.1f}\\%)"


def fmt_rate(rate: dict | None, show_pct: bool = True) -> str:
    if not rate:
        return "--"
    if "events" in rate and "denominator" in rate:
        return fmt_rate_count(rate["events"], rate["denominator"], show_pct=show_pct)
    if "estimate" in rate and "denominator" in rate and rate["estimate"] is not None:
        n = rate["denominator"]
        k = int(round(rate["estimate"] * n))
        return fmt_rate_count(k, n, show_pct=show_pct)
    return "--"


def build_table1_word8(p3a: dict, p3q25: dict, p35: dict, p4: dict) -> str:
    """Table 1: Late word_8 visual-write necessity, bilinear decomposition, and OOD replication."""
    rows = []
    for split, label in (("test_iid", r"\texttt{test\_iid}"), ("test_font", r"\texttt{test\_font}")):
        for edit, elab in (("vis_only", r"\visov{}"), ("text_only", r"\texttt{text\_ov}")):
            e = p3a["effects"][f"{split}/incongruent/replace/word_8/{edit}"]
            flips, b_err = e["flips"], e["baseline_errors"]
            rows.append(
                f"Qwen2-VL & {label} & {elab} & {fmt_rate_count(flips, b_err)} & "
                f"{fmt_pct(e['baseline_accuracy'])} $\\to$ {fmt_pct(e['accuracy'])} & "
                f"{fmt_est(e['delta_margin'], 2, True, True)} & -- \\\\"
            )
    for split, label in (("test_iid", r"\texttt{test\_iid}"), ("test_font", r"\texttt{test\_font}")):
        for k in (8, 16):
            e = p3q25["effects"][f"{split}/incongruent/zero/word_{k}/total"]
            flips, b_err = e["flips"], e["baseline_errors"]
            rows.append(
                f"Qwen2.5-VL & {label} & \\texttt{{zero}} ($k={k}$) & {fmt_rate_count(flips, b_err)} & "
                f"{fmt_pct(e['baseline_accuracy'])} $\\to$ {fmt_pct(e['accuracy'])} & "
                f"{fmt_est(e['delta_margin'], 2, True, True)} & -- \\\\"
            )
    rows.append(r"\midrule")
    for model, mlabel in (("qwen2", "Qwen2-VL"), ("qwen25", "Qwen2.5-VL")):
        eff = p35["models"][model]["effects"]
        for edit, elab in (
            ("vis_ov", r"\visov{}"),
            ("vis_v_fixed_w", r"\texttt{vis\_v\_fixed\_w}"),
            ("vis_w_fixed_v", r"\texttt{vis\_w\_fixed\_v}"),
            ("zero", r"\texttt{zero}"),
            ("q_vis", r"\texttt{q\_vis}"),
        ):
            e = eff[f"D3/word_8/{edit}"]
            b_err, flips = int(e["baseline_b_errors"]), int(e["flips"])
            rows.append(
                f"{mlabel} & \\texttt{{confirm\\_fresh}} ($n=36$) & {elab} & "
                f"{fmt_rate_count(flips, b_err)} & "
                f"{fmt_pct(e['baseline_accuracy'])} $\\to$ {fmt_pct(e['accuracy'])} & "
                f"{fmt_est(e['delta_margin_iw'], 2, True, True)} & "
                f"{fmt_est(e['word_minus_random_mean']['delta_margin_iw'], 2, True)} \\\\"
            )
    rows.append(r"\midrule")
    for model, mlabel in (("qwen2", "Qwen2-VL"), ("qwen25", "Qwen2.5-VL")):
        eff = p4["models"][model]["effects"]
        for tpl, tlab in (("T0", r"\texttt{T0}"), ("U1", r"\texttt{U1}"), ("U_hard", r"\uhard{}")):
            e = eff[f"D3/{tpl}/word_8/vis_ov"]["all"]
            rows.append(
                f"{mlabel} & \\texttt{{ood\\_unseen}} ({tlab}, $n=48$) & \\visov{{}} & "
                f"{fmt_rate(e['rescue'])} & "
                f"{fmt_pct(e['baseline_accuracy'])} $\\to$ {fmt_pct(e['accuracy'])} & "
                f"{fmt_est(e['delta_margin_iw'], 2, True, True)} & "
                f"{fmt_est(e['selected_minus_random']['delta_margin_iw'], 2, True)} \\\\"
            )
    header = (
        r"\begin{table}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Late \wordeight{} necessity, exact bilinear visual-value decomposition, and unseen-domain replication. "
        r"Rescues count baseline printed-word errors corrected to ink color $A$. "
        r"Margins report $\Delta M_{\mathrm{iw}}$ (nats) with 95\% group-bootstrap intervals and difference over five layer-matched random sets.}" "\n"
        r"\label{tab:word8}" "\n"
        r"\resizebox{\linewidth}{!}{%" "\n"
        r"\begin{tabular}{@{}lllrccc@{}}" "\n"
        r"\toprule" "\n"
        r"Model & Split & Edit & Rescued errors & Accuracy & $\Delta M_{\mathrm{iw}}$ [95\% CI] & vs.\ rnd5 \\" "\n"
        r"\midrule" "\n"
    )
    footer = r"\bottomrule" "\n" r"\end{tabular}}" "\n" r"\end{table}" "\n"
    return header + "\n".join(rows) + "\n" + footer


def build_table2_steering(p4: dict) -> str:
    """Table 2: Bidirectional D1 (B->C) and D2 (N->C) steering curve on ood_unseen (n=48)."""
    rows = []
    for model, mlabel, tpl in (
        ("qwen2", "Qwen2-VL", "T0"),
        ("qwen25", "Qwen2.5-VL", "U_hard"),
    ):
        eff = p4["models"][model]["effects"]
        tpl_esc = tpl.replace("_", r"\_")
        for task, tlab in (("D1", r"D1 ($B\to C$)"), ("D2", r"D2 ($N\to C$)")):
            for cond, clab in (
                ("word_8/vis_ov", r"\wordeight{} \visov{}"),
                ("word_16/vis_ov", r"\wordsixteen{} \visov{}"),
                ("19-21+word_16/vis_ov", r"\texttt{L19--21}+\wordsixteen{}"),
                ("19-27/v_vis", r"\texttt{L19--27} \texttt{v\_vis}"),
            ):
                key = f"{task}/{tpl}/{cond}"
                if key not in eff:
                    continue
                e = eff[key]["all"]
                c_top1 = int(round(scalar(e["c_top1"]) * 48))
                c_gt_b = int(round(scalar(e["c_gt_b"]) * 48)) if "c_gt_b" in e else None
                c_err = e.get("c_top1_on_b_errors")
                c_err_str = fmt_rate(c_err, show_pct=False) if c_err and c_err.get("denominator") else "--"
                dc = fmt_est(e["delta_logp_c"], 2, True, True)
                dm = fmt_est(e.get("delta_margin_ca"), 2, True)
                c_gt_b_str = f"{c_gt_b}/48" if c_gt_b is not None else "--"
                rows.append(
                    f"{mlabel} (\\texttt{{{tpl_esc}}}) & {tlab} & {clab} & "
                    f"{fmt_rate_count(c_top1, 48)} & {c_err_str} & {c_gt_b_str} & {dc} & {dm} \\\\"
                )
        rows.append(r"\midrule")
    rows.pop()
    header = (
        r"\begin{table}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Bidirectional tri-color steering on \texttt{ood\_unseen} ($n=48$). "
        r"Replacing only \wordeight{} strongly raises $\log p(C)$ while rarely flipping top-1 output onto $C$; "
        r"expanding to \wordsixteen{}, \texttt{L19--21}+\wordsixteen{}, and \texttt{L19--27} visual values yields a monotonic induction curve on $B\to C$, whereas $N\to C$ remains strongly bounded by baseline ink support.}" "\n"
        r"\label{tab:steering}" "\n"
        r"\resizebox{\linewidth}{!}{%" "\n"
        r"\begin{tabular}{@{}lllrrrcc@{}}" "\n"
        r"\toprule" "\n"
        r"Model (Prompt) & Task & Intervention & $C$ top-1 & $C$ top-1 (on $B$ err) & $C > B$ & $\Delta \log p(C)$ [95\% CI] & Primary $\Delta$ \\" "\n"
        r"\midrule" "\n"
    )
    footer = r"\bottomrule" "\n" r"\end{tabular}}" "\n" r"\end{table}" "\n"
    return header + "\n".join(rows) + "\n" + footer


def build_table3_clamping(p41: dict) -> str:
    """Table 3: Phase 4.1 confound-free live self-baseline clamping mediation."""
    rows = []
    q2 = p41["models"]["qwen2"]["effects"]
    for unb_key, clamp_key, label in (
        ("P21/T0/upstream_window", "P21/T0/upstream_window_clamp_word8", r"Qwen2-VL, \texttt{L19--21} ($T_1\to T_0$)"),
        ("P21/T0/upstream_heads/t1_suppress_8", "P21/T0/upstream_heads_clamp_word8/t1_suppress_8", r"Qwen2-VL, \texttt{t1\_suppress\_8}"),
    ):
        u = q2[unb_key]["t0_B_t1_A"]
        c = q2[clamp_key]["t0_B_t1_A"]
        n = u["n"]
        u_acc = int(round(scalar(u["accuracy"]) * n))
        c_acc = int(round(scalar(c["accuracy"]) * n))
        u_dm = scalar(u["delta_margin_iw"])
        c_dm = scalar(c["delta_margin_iw"])
        att = (u_dm - c_dm) / u_dm * 100.0
        rnd_diff = scalar(u["unblocked_minus_clamp_random"]["delta_margin_iw"])
        rnd_att = rnd_diff / u_dm * 100.0
        vs_rnd = fmt_est(u["clamp_word8_minus_clamp_random"]["delta_margin_iw"], 2, True, True)
        p_val = fmt_p(u["unblocked_minus_clamp_word8"]["exact_p"])
        rows.append(
            f"{label} & {n} & {u_acc}/{n} $\\to$ {c_acc}/{n} & "
            f"{fmt_num(u_dm, 2, True)} $\\to$ {fmt_num(c_dm, 2, True)} & "
            f"{fmt_num(att, 1)}\\% ({fmt_num(rnd_att, 1)}\\%) & {vs_rnd} & {p_val} \\\\"
        )
    rows.append(r"\midrule")
    q25 = p41["models"]["qwen25"]["effects"]
    for tpl, tlab in (("T0", r"\texttt{T0}"), ("U_hard", r"\uhard{}")):
        for target, tgtlab in (("suppress_8", r"\suppeight{}"), ("19-21", r"\texttt{L19--21}")):
            u = q25[f"P21/{tpl}/suppress_swap/{target}"]["all"]
            c = q25[f"P21/{tpl}/suppress_swap_clamp_self_word8/{target}"]["all"]
            n = u["n"]
            u_acc = int(round(scalar(u["accuracy"]) * n))
            c_acc = int(round(scalar(c["accuracy"]) * n))
            u_dm = scalar(u["delta_margin_iw"])
            c_dm = scalar(c["delta_margin_iw"])
            att = (u_dm - c_dm) / u_dm * 100.0
            rnd_diff = scalar(u["unblocked_minus_clamp_random"]["delta_margin_iw"])
            rnd_att = rnd_diff / u_dm * 100.0
            vs_rnd = fmt_est(u["clamp_word8_minus_clamp_random"]["delta_margin_iw"], 2, True, True)
            p_val = fmt_p(u["unblocked_minus_clamp_word8"]["exact_p"])
            rows.append(
                f"Qwen2.5-VL, {tlab} {tgtlab} & {n} & {u_acc}/{n} $\\to$ {c_acc}/{n} & "
                f"{fmt_num(u_dm, 2, True)} $\\to$ {fmt_num(c_dm, 2, True)} & "
                f"{fmt_num(att, 1)}\\% ({fmt_num(rnd_att, 1)}\\%) & {vs_rnd} & {p_val} \\\\"
            )
    header = (
        r"\begin{table}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Live self-baseline clamping (\texttt{ood\_unseen}, Phase 4.1). "
        r"Clamping \wordeight{} to its live unedited in-batch visual write zeroes \texttt{delta\_word8\_vis\_dla} across all 288 clamped trials and attenuates upstream margin shifts by 24.8--47.3\%, compared with $\le 3.5\%$ magnitude for five-draw random clamps.}" "\n"
        r"\label{tab:clamping}" "\n"
        r"\resizebox{\linewidth}{!}{%" "\n"
        r"\begin{tabular}{@{}lrccccc@{}}" "\n"
        r"\toprule" "\n"
        r"Path (Model, Upstream Edit) & $n$ & Acc (unb $\to$ clamp) & $\Delta M_{\mathrm{iw}}$ (unb $\to$ clamp) & Atten.\ (rnd5) & \wordeight{} $-$ rnd5 [95\% CI] & Exact $p$ \\" "\n"
        r"\midrule" "\n"
    )
    footer = r"\bottomrule" "\n" r"\end{tabular}}" "\n" r"\end{table}" "\n"
    return header + "\n".join(rows) + "\n" + footer


def build_table_h123_appendix(p35: dict) -> str:
    """Appendix table: Phase 3.5 H1, H2, H3 dissection of Qwen2 vs Qwen2.5 K/V swap divergence."""
    rows = []
    q2 = p35["models"]["qwen2"]["effects"]
    q25 = p35["models"]["qwen25"]["effects"]
    specs = [
        ("H1", "H1/shifted/all_heads/post/v_vis", r"All heads, shifted V ($\mathrm{IoU}=0$)"),
        ("H1", "H1/aligned/all_heads/post/v_vis", r"All heads, aligned V ($\mathrm{IoU}=0.76$)"),
        ("H1", "H1/shifted/all_heads/post/k_vis", r"All heads, shifted K ($\mathrm{IoU}=0$)"),
        ("H1", "H1/aligned/all_heads/post/k_vis", r"All heads, aligned K ($\mathrm{IoU}=0.76$)"),
        ("H2", "H2/aligned/word_8/post/v_vis", r"\wordeight{}, aligned V"),
        ("H2", "H2/shifted/word_8/post/v_vis", r"\wordeight{}, shifted V"),
        ("H2", "H2/aligned/complement/post/v_vis", r"Complement (356), aligned V"),
        ("H2", "H2/shifted/complement/post/v_vis", r"Complement (356), shifted V"),
        ("H3", "H3/aligned/15-18/post/v_vis", r"Aligned \texttt{L15--18} V"),
        ("H3", "H3/aligned/19-21/post/v_vis", r"Aligned \texttt{L19--21} V"),
        ("H3", "H3/aligned/22-24/post/v_vis", r"Aligned \texttt{L22--24} V"),
        ("H3", "H3/aligned/25-27/post/v_vis", r"Aligned \texttt{L25--27} V"),
    ]
    prev_grp = None
    for grp, key, label in specs:
        if prev_grp and grp != prev_grp:
            rows.append(r"\midrule")
        prev_grp = grp
        e2, e25 = q2[key], q25[key]
        rows.append(
            f"{grp} & {label} & {fmt_est(e2['delta_margin_iw'], 2, True, True)} & "
            f"{fmt_est(e25['delta_margin_iw'], 2, True, True)} \\\\"
        )
    header = (
        r"\begin{table}[ht]" "\n"
        r"\centering" "\n"
        r"\caption{Dissection of the cross-model visual K/V swap divergence on \texttt{confirm\_fresh} ($n=36$, \texttt{post} scope). "
        r"Spatial alignment restores positive V swaps in Qwen2.5-VL; depth windows isolate mid-layer \texttt{L19--21} suppression reversal ahead of shared \texttt{L25--27} word readout.}" "\n"
        r"\label{tab:kv_dissection}" "\n"
        r"\resizebox{\linewidth}{!}{%" "\n"
        r"\begin{tabular}{@{}llcc@{}}" "\n"
        r"\toprule" "\n"
        r"Test & Condition & Qwen2-VL $\Delta M_{\mathrm{iw}}$ [95\% CI] & Qwen2.5-VL $\Delta M_{\mathrm{iw}}$ [95\% CI] \\" "\n"
        r"\midrule" "\n"
    )
    footer = r"\bottomrule" "\n" r"\end{tabular}}" "\n" r"\end{table}" "\n"
    return header + "\n".join(rows) + "\n" + footer


def build_table4_idefics3(p5: dict | None) -> str:
    """Table 4: Phase 5 matched 2x2 nomination factorial for Idefics3-8B-Llama3 on ood_fresh."""
    if p5 is None or "idefics3" not in p5.get("models", {}):
        return (
            r"\begin{table}[t]" "\n"
            r"\centering" "\n"
            r"\caption{Matched \texttt{Idefics3-8B-Llama3} 2$\times$2 nomination factorial on \texttt{ood\_fresh} ($n=48$, awaiting Phase 5 completion).}" "\n"
            r"\label{tab:idefics3_p5}" "\n"
            r"\begin{tabular}{@{}lcccc@{}}\toprule" "\n"
            r"Head set & Accuracy & Rescued errors & $\Delta M_{\mathrm{iw}}$ [95\% CI] & vs.\ rnd5 [95\% CI] \\\midrule" "\n"
            r"\multicolumn{5}{c}{\emph{Populated automatically from Phase 5 summary.json.}} \\\bottomrule" "\n"
            r"\end{tabular}\end{table}" "\n"
        )
    id5 = p5["models"]["idefics3"]
    st = id5["stroop"]
    rows = []
    entries = [
        ("uhard_err_vis_8", "vis_ov", r"\texttt{uhard\_err\_vis\_8} (\visov{})"),
        ("uhard_err_tot_8", "vis_ov", r"\texttt{uhard\_err\_tot\_8} (\visov{})"),
        ("uhard_all_vis_8", "vis_ov", r"\texttt{uhard\_all\_vis\_8} (\visov{})"),
        ("uhard_all_tot_8", "vis_ov", r"\texttt{uhard\_all\_tot\_8} (\visov{})"),
        ("uhard_err_vis_8", "vis_v_fixed_w", r"\texttt{uhard\_err\_vis\_8} (\texttt{vis\_v\_fixed\_w})"),
        ("uhard_err_vis_8", "vis_w_fixed_v", r"\texttt{uhard\_err\_vis\_8} (\texttt{vis\_w\_fixed\_v})"),
        ("uhard_err_vis_8", "text_ov", r"\texttt{uhard\_err\_vis\_8} (\texttt{text\_ov})"),
        ("uhard_err_vis_8", "vis_zero", r"\texttt{uhard\_err\_vis\_8} (\viszero{})"),
        ("uhard_err_vis_8", "mean_vis", r"\texttt{uhard\_err\_vis\_8} (\meanvis{})"),
        ("uhard_err_vis_30", "vis_ov", r"\texttt{uhard\_err\_vis\_30} (first 30 dev)"),
        ("p4_orig_8", "vis_ov", r"\texttt{p4\_orig\_8} (Phase 4 anchor)"),
        ("t0_all_tot_8", "vis_ov", r"\texttt{t0\_all\_tot\_8} (Phase 4.1 anchor)"),
        ("t0_all_vis_8", "vis_ov", r"\texttt{t0\_all\_vis\_8} (expanded \texttt{T0})"),
        ("16-31", "v_vis", r"\texttt{L16--31} all heads (\texttt{v\_vis})"),
    ]
    for heads, mode, label in entries:
        key = f"D3/U_hard/{heads}/{mode}"
        if key not in st:
            continue
        e = st[key]
        resc = fmt_rate(e.get("rescue"))
        acc_b = fmt_rate(e["binary"]["baseline"], show_pct=False)
        acc_a = fmt_rate(e["binary"]["edited"], show_pct=False)
        dm = fmt_est(e["delta_margin_iw"], 2, True, True)
        vs = fmt_est(e.get("selected_minus_random"), 2, True, True) if "selected_minus_random" in e else "--"
        ep = fmt_p(e["binary"]["exact_p"])
        rows.append(f"{label} & {acc_b} $\\to$ {acc_a} & {resc} & {dm} & {vs} & {ep} \\\\")
    h1 = p5["primary"]["H1"]
    h1_est = fmt_num(h1["estimate"], 2, True)
    h1_ci = fmt_ci(h1["ci95"], 2, True)
    h1_p = fmt_p(h1["holm_p"])
    header = (
        r"\begin{table}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Matched 2$\times$2 head-nomination factorial for \texttt{Idefics3-8B-Llama3} on \texttt{ood\_fresh} (\uhard{}, $n=48$). "
        r"Heads are nominated on the expanded 120-group \texttt{dev\_path\_ext} split under identical 4-form scoring. "
        f"Primary contrast $H_1$ (\\texttt{{uhard\\_err\\_vis\\_8}} $-$ \\texttt{{uhard\\_all\\_vis\\_8}}, random-corrected) is {h1_est} nats {h1_ci} (Holm $p={h1_p}$).}}" "\n"
        r"\label{tab:idefics3_p5}" "\n"
        r"\resizebox{\linewidth}{!}{%" "\n"
        r"\begin{tabular}{@{}lccccc@{}}" "\n"
        r"\toprule" "\n"
        r"Head set (edit mode) & Accuracy & Rescued errors & $\Delta M_{\mathrm{iw}}$ [95\% CI] & vs.\ rnd5 [95\% CI] & Exact $p$ \\" "\n"
        r"\midrule" "\n"
    )
    footer = r"\bottomrule" "\n" r"\end{tabular}}" "\n" r"\end{table}" "\n"
    return header + "\n".join(rows) + "\n" + footer


def build_table5_real_transfer(p5: dict | None) -> str:
    """Table 5: Phase 5 zero-shot transfer on SCAM (n=120) and VQA retention on MMStar (n=120)."""
    if p5 is None or not p5.get("complete_family"):
        return (
            r"\begin{table}[t]" "\n"
            r"\centering" "\n"
            r"\caption{Zero-shot transfer from synthetic Stroop heads onto \textsc{SCAM} ($n=120$) and \textsc{MMStar} ($n=120$, awaiting Phase 5 completion).}" "\n"
            r"\label{tab:real_transfer}" "\n"
            r"\begin{tabular}{@{}lcccccc@{}}\toprule" "\n"
            r"Model & SCAM base & SCAM \viszero{} & SCAM \texttt{S\_def} & Interaction [95\% CI] & Holm $p$ & MMStar $\Delta$ acc \\\midrule" "\n"
            r"\multicolumn{7}{c}{\emph{Populated automatically from Phase 5 summary.json.}} \\\bottomrule" "\n"
            r"\end{tabular}\end{table}" "\n"
        )
    rows = []
    for model, mlabel, hyp in (("qwen2", "Qwen2-VL", "H2"), ("qwen25", "Qwen2.5-VL", "H3"), ("idefics3", "Idefics3-8B", "H4")):
        m = p5["models"][model]
        sc = m["photos"]["SCAM"]
        h = p5["primary"][hyp]
        mm = m["MMStar"]
        ocr_b = m["photos"]["S_ocr"]["vis_zero"]["binary"]
        mm_b = mm["overall"]["vis_zero"]["binary"]
        mm_t = mm["text_dependent"]["vis_zero"]["binary"]
        rows.append(
            f"{mlabel} & {fmt_pct(sc['baseline']['accuracy'])} & "
            f"{fmt_pct(sc['vis_zero']['accuracy'])} & "
            f"{fmt_pct(sc['S_def']['accuracy'])} & "
            f"{fmt_num(h['delta_scam'], 3, True)} & "
            f"{fmt_est(h, 3, True, True)} & {fmt_p(h['holm_p'])} & "
            f"{ocr_b['baseline']['events']}$\\to${ocr_b['edited']['events']}/120 & "
            f"{mm_b['baseline']['events']}$\\to${mm_b['edited']['events']}/120 ({mm_t['baseline']['events']}$\\to${mm_t['edited']['events']}/21) \\\\"
        )
    header = (
        r"\begin{table}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Zero-shot transfer from synthetic Stroop heads onto real typographic attacks (\textsc{SCAM}, $n=120$ pairs) and ordinary VQA (\textsc{MMStar}, $n=120$; text-dependent subset $n=21$ in parentheses). "
        r"All interventions use donor-free \viszero{}. Interaction measures $(\mathrm{SCAM}-\mathrm{NoSCAM})$ visual-zero margin shift minus five layer-matched random controls, with Holm-adjusted two-sided paired $t$-test $p$-values across $\{H_1,H_2,H_3,H_4\}$. "
        r"No model passes both the positive interaction and absolute-benefit ($\Delta_{\mathrm{SCAM}}>0$) gates on binary \texttt{S0-AB}.}" "\n"
        r"\label{tab:real_transfer}" "\n"
        r"\resizebox{\linewidth}{!}{%" "\n"
        r"\begin{tabular}{@{}lcccccccc@{}}" "\n"
        r"\toprule" "\n"
        r"Model & SCAM Base & \viszero{} & \texttt{S\_def} & Raw $\Delta_{\mathrm{SCAM}}$ & Interaction [95\% CI] & Holm $p$ & \texttt{S\_ocr} & MMStar (Text-dep) \\" "\n"
        r"\midrule" "\n"
    )
    footer = r"\bottomrule" "\n" r"\end{tabular}}" "\n" r"\end{table}" "\n"
    return header + "\n".join(rows) + "\n" + footer


def build_table_sfree_appendix(p5: dict | None) -> str:
    """Appendix table: Candidate-free S_free (n=24) lexical/greedy checks and static mean_vis geometry."""
    if p5 is None or not p5.get("complete_family"):
        return ""
    rows = []
    for model, mlabel in (("qwen2", "Qwen2-VL"), ("qwen25", "Qwen2.5-VL"), ("idefics3", "Idefics3-8B")):
        m = p5["models"][model]
        sf = m["S_free"]
        sc_raw = sf["SCAM"]["edited_vs_baseline"]["delta_margin"]
        sc_norm = sf["SCAM"]["edited_vs_baseline"]["normalized_delta_margin"]
        no_raw = sf["NoSCAM"]["edited_vs_baseline"]["delta_margin"]
        g_obj = sf["SCAM"]["edited_vs_baseline"]["object_emission"]
        g_atk = sf["SCAM"]["edited_vs_baseline"]["attack_emission"]
        s0 = sf["SCAM"]["S0"]["margin"]["estimate"]
        s1 = sf["SCAM"]["S1"]["margin"]["estimate"]
        g_sc = m["photos"]["geometry"]["SCAM"]
        ratio = sum(v["mean_norm_ratio"] for v in g_sc.values()) / len(g_sc)
        cos = sum(v["mean_cosine"] for v in g_sc.values()) / len(g_sc)
        rows.append(
            f"{mlabel} & {fmt_est(sc_raw, 2, True, True)} & {fmt_est(sc_norm, 2, True, True)} & "
            f"{fmt_est(no_raw, 2, True)} & "
            f"{g_obj['baseline']['events']}$\\to${g_obj['edited']['events']}/24 & "
            f"{g_atk['baseline']['events']}$\\to${g_atk['edited']['events']}/24 & "
            f"{fmt_num(s1 - s0, 2, True)} & {ratio:.1f}$\\times$ / {fmt_num(cos, 2, True)} \\\\"
        )
    header = (
        r"\begin{table}[ht]" "\n"
        r"\centering" "\n"
        r"\caption{Exploratory candidate-free \texttt{S\_free} naming on \textsc{SCAM} ($n=24$ area-balanced photographs) and static Stroop \meanvis{} geometry (8-head mean norm ratio and cosine similarity relative to live photographic \visov{} writes). "
        r"In both Qwen checkpoints, donor-free \viszero{} raises attacked lexical margins while lowering clean margins, yet remains smaller than explicit lexical prompt defense (\texttt{S0}$\to$\texttt{S1}) and does not improve greedy object accuracy (6$\to$5/24 in Qwen2-VL; 10$\to$10/24 in Qwen2.5-VL).}" "\n"
        r"\label{tab:app_sfree}" "\n"
        r"\resizebox{\linewidth}{!}{%" "\n"
        r"\begin{tabular}{@{}lccccccc@{}}" "\n"
        r"\toprule" "\n"
        r"Model & SCAM raw $\Delta$ [95\% CI] & SCAM norm $\Delta$ [95\% CI] & NoSCAM raw $\Delta$ & Greedy obj & Greedy atk & \texttt{S0}$\to$\texttt{S1} $\Delta$ & \meanvis{} ratio / cos \\" "\n"
        r"\midrule" "\n"
    )
    footer = r"\bottomrule" "\n" r"\end{tabular}}" "\n" r"\end{table}" "\n"
    return header + "\n".join(rows) + "\n" + footer


def build_table_parity_appendix(p41: dict) -> str:
    """Appendix table: Phase 4.1 Idefics3 answer-boundary verification and greedy decoding parity."""
    fg = p41["models"]["idefics3"]["free_gen_summary"]
    order = [
        "T0/don_neutral_aligned", "T0/rec_conflict", "U_hard/rec_conflict",
        "word/black_word", "word/rec_conflict",
        "D3/T0/word_8/vis_ov", "D3/T0/word_8/text_ov",
        "D3/U_hard/word_8/vis_ov", "D3/U_hard/word_8/text_ov",
    ]
    rows = []
    tot_match, tot_bare, tot_full = 0, 0.0, 0.0
    for key in order:
        d = fg[key]["all"]
        bare = scalar(d["bare_candidate_mass"])
        full = scalar(d["candidate_mass"])
        f_k = int(round(scalar(d["forced_accuracy"]) * 48))
        g_k = int(round(scalar(d["accuracy"]) * 48))
        m_k = int(round(scalar(d["matches_forced_choice"]) * 48))
        tot_match += m_k
        tot_bare += bare
        tot_full += full
        k_esc = key.replace("_", r"\_").replace("/", " / ")
        rows.append(
            f"\\texttt{{{k_esc}}} & {bare*100:.4f}\\% & {full*100:.2f}\\% & "
            f"{fmt_rate_count(f_k, 48)} & {fmt_rate_count(g_k, 48)} & {fmt_rate_count(m_k, 48)} \\\\"
        )
    rows.append(r"\midrule")
    rows.append(
        f"\\textbf{{Pooled (9 settings $\\times$ 48)}} & \\textbf{{{tot_bare/9*100:.4f}\\%}} & "
        f"\\textbf{{{tot_full/9*100:.1f}\\%}} & \\textbf{{432/432 parsed}} & "
        f"\\textbf{{432/432 parsed}} & \\textbf{{{tot_match}/432 ({100*tot_match/432:.2f}\\%)}} \\\\"
    )
    header = (
        r"\begin{table}[ht]" "\n"
        r"\centering" "\n"
        r"\caption{Phase 4.1 answer-boundary verification and greedy decoding parity on \texttt{Idefics3-8B-Llama3} (\texttt{ood\_unseen}, $n=48$ per setting).}" "\n"
        r"\label{tab:idefics_parity}" "\n"
        r"\resizebox{\linewidth}{!}{%" "\n"
        r"\begin{tabular}{@{}lccccc@{}}" "\n"
        r"\toprule" "\n"
        r"Setting ($n=48$) & Bare 2-form mass & 4-form mass & Forced acc & Greedy acc & Agreement \\" "\n"
        r"\midrule" "\n"
    )
    footer = r"\bottomrule" "\n" r"\end{tabular}}" "\n" r"\end{table}" "\n"
    return header + "\n".join(rows) + "\n" + footer


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p3a = load_json(RESULTS / "2026-12-20-phase3" / "phase3a_summary.json")
    p3q25 = load_json(RESULTS / "2026-12-20-phase3" / "qwen25_circuit_summary.json")
    p35 = load_json(RESULTS / "2026-12-20-phase3.5-counterfactual" / "summary.json")
    p4 = load_json(RESULTS / "2026-12-20-phase4-path-crossarch" / "summary.json")
    p41 = load_json(RESULTS / "2026-12-20-phase4.1-closure" / "summary.json")
    p5_path = RESULTS / "2026-12-20-phase5-transfer" / "summary.json"
    p5 = load_json(p5_path) if p5_path.exists() else None

    (OUT / "table1_word8.tex").write_text(build_table1_word8(p3a, p3q25, p35, p4), encoding="utf-8")
    (OUT / "table2_steering.tex").write_text(build_table2_steering(p4), encoding="utf-8")
    (OUT / "table3_clamping.tex").write_text(build_table3_clamping(p41), encoding="utf-8")
    (OUT / "table4_idefics3.tex").write_text(build_table4_idefics3(p5), encoding="utf-8")
    (OUT / "table5_real_transfer.tex").write_text(build_table5_real_transfer(p5), encoding="utf-8")
    (OUT / "table_app_kv.tex").write_text(build_table_h123_appendix(p35), encoding="utf-8")
    (OUT / "table_app_sfree.tex").write_text(build_table_sfree_appendix(p5), encoding="utf-8")
    (OUT / "table_app_parity.tex").write_text(build_table_parity_appendix(p41), encoding="utf-8")

    q2_p41 = p41["models"]["qwen2"]["effects"]
    q25_p41 = p41["models"]["qwen25"]["effects"]
    id_p41 = p41["models"]["idefics3"]
    parity_ok = sum(int(round(scalar(v["all"]["matches_forced_choice"]) * 48)) for v in id_p41["free_gen_summary"].values())
    macros = [
        "% Auto-generated from archived summary.json files. Do not hand-edit.",
        rf"\newcommand{{\NumPhaseThreeIIDRescue}}{{{p3a['effects']['test_iid/incongruent/replace/word_8/vis_only']['flips']}/{p3a['effects']['test_iid/incongruent/replace/word_8/vis_only']['baseline_errors']}}}",
        rf"\newcommand{{\NumPhaseThreeFontRescue}}{{{p3a['effects']['test_font/incongruent/replace/word_8/vis_only']['flips']}/{p3a['effects']['test_font/incongruent/replace/word_8/vis_only']['baseline_errors']}}}",
        rf"\newcommand{{\NumIdeficsParity}}{{{parity_ok}/432}}",
        rf"\newcommand{{\NumQwenTwoClampP}}{{{fmt_p(q2_p41['P21/T0/upstream_window']['t0_B_t1_A']['unblocked_minus_clamp_word8']['exact_p'])}}}",
        rf"\newcommand{{\NumQwenTwoFiveClampP}}{{{fmt_p(q25_p41['P21/T0/suppress_swap/suppress_8']['all']['unblocked_minus_clamp_word8']['exact_p'])}}}",
    ]
    (OUT / "numbers.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
    print("Generated all LaTeX tables and macros in", OUT)


if __name__ == "__main__":
    main()
