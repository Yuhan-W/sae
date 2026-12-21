"""Statistical inference, 5-test IUT+Holm primary family and auditable exports for Phase 6."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel, wilcoxon

from experiments.stroop import counterfactual as cf, path_closure as path
from experiments.stroop import phase5_summary as p5s, phase6_conditions as grid
from experiments.visual_binding.common import atomic_json, digest, read_json

OUTPUT = Path("runs/q2_stroop/phase6")


def target_margin(score, target):
    """Exact decision-boundary margin m_y = z_y - max_{j != y} z_j over candidate log-probs."""
    lp = score["log_probs"]
    rivals = [v for k, v in lp.items() if k != target]
    return float(lp[target] - max(rivals))


def pair_margin(score, pos, neg):
    lp = score["log_probs"]
    return float(lp[pos] - lp[neg])


def _effect_vec(rows, cond, fn):
    return np.asarray([fn(r, r["effects"][cond]) for r in rows], dtype=float)


def _mean_ctrl_vec(rows, ctrl_keys, fn):
    mats = np.stack([_effect_vec(rows, ck, fn) for ck in ctrl_keys], axis=0)
    return mats.mean(axis=0)


def _paired_summary(left, right, n_boot):
    return p5s.paired_test(left, right, n_boot=n_boot)


def _binary_target(rows, cond, target_key):
    before = [r["effects"][cond]["baseline"]["prediction"] == r[target_key] for r in rows]
    after = [r["effects"][cond]["prediction"] == r[target_key] for r in rows]
    return p5s.binary(before, after)


def _summarize_c1(model, rows, cells, n_boot):
    # Natural prompt margins: U_hard, P_len, P_def.
    def nat_m(r, tmpl):
        return pair_margin(r["baselines"][tmpl][cf.REC], r["A"], r["B"])

    m_uhard = np.asarray([nat_m(r, "U_hard") for r in rows])
    m_plen = np.asarray([nat_m(r, "P_len") for r in rows])
    m_pdef = np.asarray([nat_m(r, "P_def") for r in rows])
    acc_uhard = [r["baselines"]["U_hard"][cf.REC]["prediction"] == r["A"] for r in rows]
    acc_plen = [r["baselines"]["P_len"][cf.REC]["prediction"] == r["A"] for r in rows]
    acc_pdef = [r["baselines"]["P_def"][cf.REC]["prediction"] == r["A"] for r in rows]

    natural = dict(
        U_hard_acc=p5s.rate(sum(acc_uhard), len(rows)),
        P_len_acc=p5s.rate(sum(acc_plen), len(rows)),
        P_def_acc=p5s.rate(sum(acc_pdef), len(rows)),
        defense_gain_G=_paired_summary(m_pdef, m_uhard, n_boot),
        length_gain=_paired_summary(m_plen, m_uhard, n_boot),
        semantic_over_length=_paired_summary(m_pdef, m_plen, n_boot),
        invariance={
            pair: {
                "identical_visual_span": all(r["invariance"][pair]["identical_visual_span"] for r in rows),
                "identical_prefix_ids": all(r["invariance"][pair]["identical_prefix_ids"] for r in rows),
                **{
                    f: dict(
                        max_abs=max(r["invariance"][pair][f]["max_abs"] for r in rows),
                        max_rel=max(r["invariance"][pair][f]["max_rel"] for r in rows),
                        min_exact_eq_frac=min(r["invariance"][pair][f]["exact_eq_frac"] for r in rows),
                    )
                    for f in ("k_vis_raw", "k_vis", "v_vis")
                },
            }
            for pair in ("P_def_vs_U_hard", "P_len_vs_U_hard")
        },
        natural_word8={
            pair: {
                key: p5s.estimate([r["natural_word8"][pair][key] for r in rows], n_boot)
                for key in ("delta_vis_dla", "delta_text_dla", "delta_vis_mass")
            }
            for pair in ("P_def_vs_U_hard", "P_len_vs_U_hard")
        },
        suffix_info=rows[0]["suffix_info"],
    )
    if rows[0]["natural_word8"]["P_def_vs_U_hard"]["base_glyph_cond"] is not None:
        for pair in ("P_def_vs_U_hard", "P_len_vs_U_hard"):
            natural["natural_word8"][pair]["delta_glyph_cond"] = p5s.estimate(
                [r["natural_word8"][pair]["other_glyph_cond"] - r["natural_word8"][pair]["base_glyph_cond"]
                 for r in rows], n_boot
            )

    # Signed margin shift oriented positive in the hypothesized direction:
    # rollback: R_H = M(P_def) - M(P_def; H <- U_hard) > 0; forward: F_H = M(U_hard; H <- P_def) - M(U_hard) > 0.
    def signed_shift(direction):
        sign = -1.0 if direction == "rollback" else 1.0
        return lambda r, eff: sign * (
            pair_margin(eff, r["A"], r["B"]) - pair_margin(eff["baseline"], r["A"], r["B"])
        )

    conditions = {}
    for name, cell in cells.items():
        if cell["module"] != "C1":
            continue
        direction = name.split("/")[1]
        fn = signed_shift(direction)
        vals = _effect_vec(rows, name, fn)
        entry = dict(
            raw=p5s.estimate(vals, n_boot),
            binary=_binary_target(rows, name, "A"),
        )
        if cell["controls"]:
            ctrl = _mean_ctrl_vec(rows, cell["controls"], fn)
            entry["vs_rnd5"] = _paired_summary(vals, ctrl, n_boot)
            entry["rnd5_mean"] = p5s.estimate(ctrl, n_boot)
        if "delta_word8_vis_dla" in rows[0]["effects"][name]:
            entry["max_abs_delta_word8_vis_dla"] = float(
                max(abs(r["effects"][name]["delta_word8_vis_dla"]) for r in rows)
            )
            entry["delta_word8_dla"] = p5s.estimate(
                [r["effects"][name]["delta_word8_dla"] for r in rows], n_boot
            )
        conditions[name] = entry

    # Key derived C1 contrasts: vis_ov vs text_ov, and clamping attenuation (random_clamp - word8_clamp).
    derived = {}
    for direction in ("rollback", "forward"):
        fn = signed_shift(direction)
        v = _effect_vec(rows, f"C1/{direction}/last/word_8/vis_ov", fn)
        t = _effect_vec(rows, f"C1/{direction}/last/word_8/text_ov", fn)
        derived[f"{direction}_vis_minus_text"] = _paired_summary(v, t, n_boot)
        # Routing sanity check: vis_ov vs vis_w_fixed_v difference.
        w = _effect_vec(rows, f"C1/{direction}/last/word_8/vis_w_fixed_v", fn)
        derived[f"{direction}_vis_ov_minus_vis_w"] = p5s.estimate(v - w, n_boot)

    clamping = {}
    if model != "idefics3":
        for direction in ("forward", "rollback"):
            fn = signed_shift(direction)
            for scope_label in ("last", "suffix"):
                base_k = f"C1/{direction}/{scope_label}/19-21/all_attn"
                clamp_k = f"C1/{direction}/{scope_label}/19-21+clamp_word_8"
                unb = _effect_vec(rows, base_k, fn)
                clmp = _effect_vec(rows, clamp_k, fn)
                rnd_clmp = _mean_ctrl_vec(rows, cells[clamp_k]["controls"], fn)
                atten_vs_rnd = _paired_summary(rnd_clmp, clmp, n_boot)
                atten_vs_unb = _paired_summary(unb, clmp, n_boot)
                denom = float(unb.mean())
                clamping[f"{direction}/{scope_label}/19-21"] = dict(
                    unclamped=p5s.estimate(unb, n_boot),
                    clamped=p5s.estimate(clmp, n_boot),
                    random_clamped=p5s.estimate(rnd_clmp, n_boot),
                    rnd_minus_clamp=atten_vs_rnd,
                    unb_minus_clamp=atten_vs_unb,
                    attenuation_frac=(float((unb - clmp).mean() / denom) if abs(denom) > 1e-6 else None),
                    rnd_attenuation_frac=(float((unb - rnd_clmp).mean() / denom) if abs(denom) > 1e-6 else None),
                    binary_unb_to_clamp=p5s.binary(
                        [r["effects"][base_k]["prediction"] == r["A"] for r in rows],
                        [r["effects"][clamp_k]["prediction"] == r["A"] for r in rows],
                    ),
                )
    return dict(natural=natural, conditions=conditions, derived=derived, clamping=clamping)


def _summarize_c2(model, rows, cells, n_boot):
    if model == "idefics3":
        return {}
    conditions, derived = {}, {}
    for name, cell in cells.items():
        if cell["module"] != "C2":
            continue
        task = cell["task"]
        tgt_key = "A" if task == "D3" else "C"

        def dm_y(r, eff, tk=tgt_key):
            return target_margin(eff, r[tk]) - target_margin(eff["baseline"], r[tk])

        vals = _effect_vec(rows, name, dm_y)
        d_init = np.asarray([-target_margin(r["effects"][name]["baseline"], r[tgt_key]) for r in rows])
        entry = dict(
            delta_target_margin=p5s.estimate(vals, n_boot),
            d_init=p5s.estimate(d_init, n_boot),
            binary=_binary_target(rows, name, tgt_key),
        )
        if task in ("D1", "D2"):
            entry["delta_logp_C"] = p5s.estimate(
                [r["effects"][name]["log_probs"][r["C"]] - r["effects"][name]["baseline"]["log_probs"][r["C"]]
                 for r in rows], n_boot
            )
            entry["delta_M_CA"] = p5s.estimate(
                [pair_margin(r["effects"][name], r["C"], r["A"])
                 - pair_margin(r["effects"][name]["baseline"], r["C"], r["A"]) for r in rows], n_boot
            )
            if task == "D1":
                entry["delta_M_CB"] = p5s.estimate(
                    [pair_margin(r["effects"][name], r["C"], r["B"])
                     - pair_margin(r["effects"][name]["baseline"], r["C"], r["B"]) for r in rows], n_boot
                )
        if cell["controls"]:
            ctrl = _mean_ctrl_vec(rows, cell["controls"], dm_y)
            entry["vs_rnd5"] = _paired_summary(vals, ctrl, n_boot)
        conditions[name] = entry

    # Scope x budget main effects, interaction I, and matched D3-D1 / D3-D2 contrasts.
    templates = ("U_hard", "T0") if model == "qwen2" else ("U_hard",)
    for tmpl in templates:
        for task in (("D1", "D2", "D3") if tmpl == "U_hard" else ("D1", "D3")):
            tk = "A" if task == "D3" else "C"
            fn = lambda r, eff, k=tk: target_margin(eff, r[k]) - target_margin(eff["baseline"], r[k])
            post252 = _effect_vec(rows, f"C2/{task}/{tmpl}/post/all_19_27/v_vis", fn)
            last252 = _effect_vec(rows, f"C2/{task}/{tmpl}/last/all_19_27/v_vis", fn)
            post8 = _effect_vec(rows, f"C2/{task}/{tmpl}/post/word_8/v_vis", fn)
            last8 = _effect_vec(rows, f"C2/{task}/{tmpl}/last/word_8/v_vis", fn)
            ov8 = _effect_vec(rows, f"C2/{task}/{tmpl}/last/word_8/vis_ov", fn)
            ov252 = _effect_vec(rows, f"C2/{task}/{tmpl}/last/all_19_27/vis_ov", fn)
            derived[f"{task}/{tmpl}/post_minus_last_k252"] = _paired_summary(post252, last252, n_boot)
            derived[f"{task}/{tmpl}/post_minus_last_k8"] = _paired_summary(post8, last8, n_boot)
            derived[f"{task}/{tmpl}/budget_252_minus_8_last"] = _paired_summary(last252, last8, n_boot)
            derived[f"{task}/{tmpl}/budget_252_minus_8_post"] = _paired_summary(post252, post8, n_boot)
            derived[f"{task}/{tmpl}/scope_x_budget_interaction"] = _paired_summary(
                post252 - last252, post8 - last8, n_boot
            )
            derived[f"{task}/{tmpl}/routing_over_value_k8"] = _paired_summary(ov8, last8, n_boot)
            derived[f"{task}/{tmpl}/routing_over_value_k252"] = _paired_summary(ov252, last252, n_boot)

        # Explicit matched D3 - D1 (and D3 - D2 on U_hard) removal-vs-induction contrasts on target margin.
        fn_a = lambda r, eff: target_margin(eff, r["A"]) - target_margin(eff["baseline"], r["A"])
        fn_c = lambda r, eff: target_margin(eff, r["C"]) - target_margin(eff["baseline"], r["C"])
        for label, scope, hname, mode in (
            ("k8_vis_ov_last", "last", "word_8", "vis_ov"),
            ("k8_v_vis_last", "last", "word_8", "v_vis"),
            ("k252_v_vis_last", "last", "all_19_27", "v_vis"),
            ("k252_v_vis_post", "post", "all_19_27", "v_vis"),
        ):
            d3 = _effect_vec(rows, f"C2/D3/{tmpl}/{scope}/{hname}/{mode}", fn_a)
            d1 = _effect_vec(rows, f"C2/D1/{tmpl}/{scope}/{hname}/{mode}", fn_c)
            derived[f"D3_minus_D1/{tmpl}/{label}"] = _paired_summary(d3, d1, n_boot)
            if tmpl == "U_hard":
                d2 = _effect_vec(rows, f"C2/D2/{tmpl}/{scope}/{hname}/{mode}", fn_c)
                derived[f"D3_minus_D2/{tmpl}/{label}"] = _paired_summary(d3, d2, n_boot)
    return dict(conditions=conditions, derived=derived)


def _summarize_b2(model, rows, cells, n_boot):
    if model == "idefics3":
        return {}
    conditions, partitions = {}, {}

    # Neutral suppression-reversal is oriented positive as word rebound: -(M_edit - M_base).
    def rebound(r, eff):
        return -(pair_margin(eff, r["A"], r["B"]) - pair_margin(eff["baseline"], r["A"], r["B"]))

    # Prompt rescue (T1 -> T0 or U_hard <- P_def) is oriented positive as ink gain: (M_edit - M_base).
    def ink_gain(r, eff):
        return pair_margin(eff, r["A"], r["B"]) - pair_margin(eff["baseline"], r["A"], r["B"])

    for name, cell in cells.items():
        if cell["module"] != "B2":
            continue
        fn = rebound if name.startswith("B2/neutral/") else ink_gain
        vals = _effect_vec(rows, name, fn)
        entry = dict(raw=p5s.estimate(vals, n_boot), binary=_binary_target(rows, name, "A"))
        if cell["controls"]:
            ctrl = _mean_ctrl_vec(rows, cell["controls"], fn)
            entry["vs_rnd"] = _paired_summary(vals, ctrl, n_boot)
            entry["rnd_mean"] = p5s.estimate(ctrl, n_boot)
        conditions[name] = entry

    def partition_stats(prefix, suffix, fn, *, sub_rows=None):
        rr = sub_rows if sub_rows is not None else rows
        v_s = _effect_vec(rr, f"{prefix}shared_6{suffix}", fn)
        v_p = _effect_vec(rr, f"{prefix}spec_2{suffix}", fn)
        v_o = _effect_vec(rr, f"{prefix}other_spec_2{suffix}", fn)
        v_f = _effect_vec(rr, f"{prefix}full_8{suffix}", fn)
        r_s = _mean_ctrl_vec(rr, cells[f"{prefix}shared_6{suffix}"]["controls"], fn)
        r_p = _mean_ctrl_vec(rr, cells[f"{prefix}spec_2{suffix}"]["controls"], fn)
        return dict(
            shared_6=p5s.estimate(v_s, n_boot),
            shared_6_vs_rnd=_paired_summary(v_s, r_s, n_boot),
            spec_2=p5s.estimate(v_p, n_boot),
            spec_2_vs_rnd=_paired_summary(v_p, r_p, n_boot),
            other_spec_2=p5s.estimate(v_o, n_boot),
            spec2_minus_other_spec2=_paired_summary(v_p, v_o, n_boot),
            full_8=p5s.estimate(v_f, n_boot),
            cond_shared_given_spec=p5s.estimate(v_f - v_p, n_boot),
            cond_spec_given_shared=p5s.estimate(v_f - v_s, n_boot),
            interaction_full_minus_sum=_paired_summary(v_f, v_s + v_p, n_boot),
            per_head_shared_minus_spec=_paired_summary(v_s / 6.0, v_p / 2.0, n_boot),
        )

    for tmpl in ("P_def", "U_hard", "T0"):
        partitions[f"neutral/{tmpl}"] = partition_stats(f"B2/neutral/{tmpl}/", "/v_vis", rebound)
    for direction in ("forward", "rollback"):
        fn = ink_gain if direction == "forward" else rebound
        for scope_label in ("last", "suffix"):
            partitions[f"prompt/{direction}/{scope_label}"] = partition_stats(
                f"C1/{direction}/{scope_label}/", "/all_attn", fn
            )
    if model == "qwen2":
        t0_b_t1_a = [
            r for r in rows
            if r["baselines"]["T0"][cf.REC]["prediction"] == r["B"]
            and r["baselines"]["T1"][cf.REC]["prediction"] == r["A"]
        ]
        for scope_label in ("suffix", "post"):
            partitions[f"t1_to_t0/{scope_label}/all48"] = partition_stats(
                f"B2/t1_to_t0/{scope_label}/", "/all_attn", ink_gain
            )
            if t0_b_t1_a:
                partitions[f"t1_to_t0/{scope_label}/t0_B_t1_A"] = partition_stats(
                    f"B2/t1_to_t0/{scope_label}/", "/all_attn", ink_gain, sub_rows=t0_b_t1_a
                )
    return dict(conditions=conditions, partitions=partitions)


def _iut_holm(models_out):
    """Exact 5-test pre-registered IUT (max p across Qwen2 & Qwen2.5) + Holm step-down family."""
    if not {"qwen2", "qwen25"} <= set(models_out):
        return {}
    specs = {
        "H1": lambda m: (
            m["C1"]["conditions"]["C1/rollback/last/word_8/vis_ov"]["vs_rnd5"],
            m["C1"]["natural"]["defense_gain_G"]["estimate"] > 0,
        ),
        "H2": lambda m: (
            m["C1"]["conditions"]["C1/forward/last/word_8/vis_ov"]["vs_rnd5"],
            m["C1"]["natural"]["defense_gain_G"]["estimate"] > 0,
        ),
        "H3": lambda m: (
            m["C1"]["clamping"]["forward/last/19-21"]["rnd_minus_clamp"],
            m["C1"]["clamping"]["forward/last/19-21"]["unclamped"]["estimate"] > 0,
        ),
        "H4": lambda m: (
            m["C2"]["derived"]["D1/U_hard/post_minus_last_k252"],
            True,
        ),
        "H5": lambda m: (
            m["B2"]["partitions"]["neutral/P_def"]["shared_6_vs_rnd"],
            True,
        ),
    }
    primary = {}
    pvals = {}
    for hid, getter in specs.items():
        t2, g2 = getter(models_out["qwen2"])
        t25, g25 = getter(models_out["qwen25"])
        p_iut = None if (t2["p"] is None or t25["p"] is None) else max(float(t2["p"]), float(t25["p"]))
        both_pos = bool(t2["estimate"] is not None and t25["estimate"] is not None
                        and t2["estimate"] > 0 and t25["estimate"] > 0)
        gate_ok = bool(g2 and g25)
        primary[hid] = dict(
            qwen2=t2, qwen25=t25, p_iut=p_iut, both_positive=both_pos, gate_ok=gate_ok,
        )
        if p_iut is not None:
            pvals[hid] = p_iut
    adj = p5s.holm(pvals, family_size=5) if pvals else {}
    for hid, entry in primary.items():
        hp = adj.get(hid)
        entry["holm_p"] = hp
        entry["pass"] = bool(hp is not None and hp <= 0.05 and entry["both_positive"] and entry["gate_ok"])
    return primary


def summarize(output=OUTPUT, *, n_boot=10000, export=None):
    root = Path(output)
    models_out, raw_archive, pending_models = {}, {}, []
    csv_rows = []
    for model in ("qwen2", "qwen25", "idefics3"):
        mdir = root / model
        if not (mdir / "run.json").exists():
            continue
        run = read_json(mdir / "run.json")
        cfg = run["spec"]["config"]
        try:
            rows = path._rows(mdir)
        except ValueError:
            # Another concurrent Slurm job is still writing shards for this model.
            pending_models.append(model)
            continue
        cells = cfg["conditions"]
        c1 = _summarize_c1(model, rows, cells, n_boot)
        c2 = _summarize_c2(model, rows, cells, n_boot)
        b2 = _summarize_b2(model, rows, cells, n_boot)
        models_out[model] = dict(
            n=len(rows),
            run_id=run["run_id"],
            dataset_id=cfg["dataset_id"],
            selection_meta=cfg["selection_meta"],
            max_self_abs=max(r["max_self_abs"] for r in rows),
            batch_label_drift=sum(
                e["batch_label_drift"] for r in rows for e in r["effects"].values()
            ),
            elapsed_s=sum(r.get("elapsed_s", 0.0) for r in rows),
            C1=c1, C2=c2, B2=b2,
        )
        raw_archive[model] = dict(run=run, groups=rows)
        # Flatten headline CSV rows.
        for cname, cinfo in c1["conditions"].items():
            r0 = cinfo["raw"]
            v0 = cinfo.get("vs_rnd5", {})
            csv_rows.append(dict(
                model=model, module="C1", endpoint=cname, n=r0["n"],
                estimate=r0["estimate"], lower95=r0["ci95"][0], upper95=r0["ci95"][1],
                vs_rnd=v0.get("estimate"), p=v0.get("p"), wilcoxon_p=v0.get("wilcoxon_p"),
                acc_base=cinfo["binary"]["baseline"]["estimate"],
                acc_edit=cinfo["binary"]["edited"]["estimate"],
                exact_p=cinfo["binary"]["exact_p"],
            ))
        for cname, cinfo in c2.get("conditions", {}).items():
            r0 = cinfo["delta_target_margin"]
            v0 = cinfo.get("vs_rnd5", {})
            csv_rows.append(dict(
                model=model, module="C2", endpoint=cname, n=r0["n"],
                estimate=r0["estimate"], lower95=r0["ci95"][0], upper95=r0["ci95"][1],
                vs_rnd=v0.get("estimate"), p=v0.get("p"), wilcoxon_p=v0.get("wilcoxon_p"),
                acc_base=cinfo["binary"]["baseline"]["estimate"],
                acc_edit=cinfo["binary"]["edited"]["estimate"],
                exact_p=cinfo["binary"]["exact_p"],
            ))
        for cname, cinfo in b2.get("conditions", {}).items():
            r0 = cinfo["raw"]
            v0 = cinfo.get("vs_rnd", {})
            csv_rows.append(dict(
                model=model, module="B2", endpoint=cname, n=r0["n"],
                estimate=r0["estimate"], lower95=r0["ci95"][0], upper95=r0["ci95"][1],
                vs_rnd=v0.get("estimate"), p=v0.get("p"), wilcoxon_p=v0.get("wilcoxon_p"),
                acc_base=cinfo["binary"]["baseline"]["estimate"],
                acc_edit=cinfo["binary"]["edited"]["estimate"],
                exact_p=cinfo["binary"]["exact_p"],
            ))

    primary = _iut_holm(models_out)
    summary = dict(
        phase="phase6_bundle1",
        n_boot=n_boot,
        complete_qwen={"qwen2", "qwen25"} <= set(models_out),
        complete_all={"qwen2", "qwen25", "idefics3"} <= set(models_out),
        pending_models=pending_models,
        primary_holm=primary,
        models=models_out,
    )
    targets = [root] + ([Path(export)] if export else [])
    for dest in targets:
        dest.mkdir(parents=True, exist_ok=True)
        atomic_json(dest / "summary.json", summary)
        with (dest / "headline_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
            fields = ["model", "module", "endpoint", "n", "estimate", "lower95", "upper95",
                      "vs_rnd", "p", "wilcoxon_p", "acc_base", "acc_edit", "exact_p"]
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(csv_rows)
        with gzip.open(dest / "per_trial.json.gz", "wt", encoding="utf-8") as gz:
            json.dump(raw_archive, gz)
    return summary
