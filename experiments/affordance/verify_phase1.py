"""Recompute the published Q4 summaries from exported scores using only the standard library."""

from collections import defaultdict
from csv import DictReader
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results" / "2026-12-17-phase1"
DIRECTIONS = ("radial_to_arm", "arm_to_radial")
BLOCKS = ("panela", "panelb", "combined")
SIZES = ("n60", "n120")
CONTROLS = ("arc", "rotation", "mirror")
SCORES = ("endpoint", "change", "order", "x", "half", "relative")


def check(condition, description):
    if not condition:
        raise ValueError(description)


def equal(left, right, label):
    a, b = float(left), float(right)
    check(math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-10),
          f"{label} expected {right}, got {left}")


def load_tables(root, spec):
    tables = {}
    for path in sorted(root.rglob("*.csv")):
        key = path.relative_to(root).as_posix()
        check(key in spec, f"Unexpected table {key}")
        check(sha256(path.read_bytes()).hexdigest() == spec[key]["sha256"], f"Digest mismatch {key}")
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(DictReader(stream))
        check(len(rows) == spec[key]["rows"], f"Row count {key}")
        tables[key] = rows
    check(tables.keys() == spec.keys(), "Missing table")
    return tables


def index(rows, *keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    check(len(result) == len(rows), f"Duplicate key in {keys}")
    return result


def percentile(values):
    values = sorted(map(float, values))
    pos = 0.95 * (len(values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (pos - lo) * (values[hi] - values[lo])


def first_multiple(width, gap):
    """First multiple of 60 with a strictly positive gap after the illustrative deduction."""
    if gap <= 0:
        return None
    return 60 * (1 + math.floor(width ** 2 * math.log(40) / (120 * gap ** 2)))


def selected_site(grid):
    pairs = index(grid, "site", "direction")
    sites = {s for s, _ in pairs}
    check(len(sites) == 33 and set(pairs) == set(product(sites, DIRECTIONS)), "Site roster")
    allowed = {f"{s}_{layer}" for s in ("image_mean", "final_reach") for layer in (6, 14, 24)}
    for (site, direction), row in pairs.items():
        check(row["eligible"] == str(site in allowed), f"Eligibility {site} {direction}")

    def objective(site):
        worst = [max(float(pairs[site, d][metric]) for d in DIRECTIONS)
                 for metric in ("change_rmse", "endpoint_rmse")]
        return (*worst, int(site.rsplit("_", 1)[1]), not site.startswith("image_mean"))

    winner = min(allowed, key=objective)
    for (site, _), row in pairs.items():
        check(row["chosen"] == str(site == winner), f"Selection {site}")
    return {d: pairs[winner, d] for d in DIRECTIONS}


def check_dev(tables, selected):
    levels = defaultdict(list)
    for row in tables["dev_endpoints.csv"]:
        levels[row["direction"], row["group"]].append(row)
    groups = index(tables["dev_group_scores.csv"], "direction", "group")
    expected = {(d, f"dev_c{cell:02d}_r{i}") for d, cell, i in product(DIRECTIONS, range(15), range(2))}
    check(set(levels) == set(groups) == expected, "Development roster")
    for key, rows in levels.items():
        check(len(rows) == 2, f"Endpoint pair {key}")
        ends, changes, orders = [], [], []
        for r in rows:
            ref, pred = (max(-64, min(64, float(r[k]))) for k in ("raw_reference", "raw_m"))
            truth, base = float(r["true_m"]), float(r["m0"])
            delta = truth - base
            ends.append((pred - truth) ** 2)
            changes.append((pred - ref - delta) ** 2)
            same = (base >= 0) == (truth >= 0)
            check(same == bool(int(r["same_side"])), f"Truth status {key}")
            if same:
                orders.append(0.5 if pred == ref else float((pred - ref) * delta > 0))
        check({float(r["true_m"]) - float(r["m0"]) for r in rows} == {-16, 16}, f"Edits {key}")
        for metric, value in (("endpoint", 1 - fmean(ends) / 512),
                              ("change", 1 - fmean(changes) / 256), ("order", fmean(orders))):
            equal(value, groups[key][metric], (key, metric))
    for direction, row in selected.items():
        for metric in ("endpoint", "change", "order"):
            value = fmean(float(g[metric]) for (d, _), g in groups.items() if d == direction)
            equal(value, row[metric + "_dev"], (direction, metric))


def check_nulls(tables, selected):
    nulls = index(tables["pilot/null_draws.csv"], "size", "direction", "draw")
    original = index(tables["null_draws.csv"], "direction", "draw")
    calibration = index(tables["pilot/calibration.csv"], "size", "direction", "statistic")
    check((len(nulls), len(original), len(calibration)) == (800, 400, 24), "Null bank sizes")
    for size, direction, metric in product(SIZES, DIRECTIONS, SCORES):
        key = size, direction, metric
        rec = calibration[key]
        bank = [float(nulls[size, direction, str(i)][metric]) for i in range(200)]
        q95 = percentile(bank)
        floor = 0.5 if metric == "order" else max(q95, 0.5 if metric in ("half", "relative") else 0)
        for k, val in (("q95", q95), ("floor", floor), ("lower_MC", sorted(bank)[183]),
                       ("upper_MC", sorted(bank)[196]), ("draws", 200)):
            equal(val, rec[k], (*key, k))
        if size == "n60":
            for i, val in enumerate(bank, start=1):
                equal(val, original[direction, str(i)][metric], (*key, i))
            equal(rec["old_dev"], selected[direction][metric + "_dev"], key)
            equal(floor, selected[direction][metric + "_gate"], key)
    return calibration


def check_panels(tables, spec, calibration):
    perf = index(tables["pilot/performance.csv"], "direction", "block", "size")
    ctl = index(tables["pilot/controls.csv"], "direction", "block", "size")
    grouped = index(tables["pilot/group_diagnostics.csv"], "direction", "group")
    paired = index(tables["pilot/paired.csv"], "direction", "block")
    precision = index(tables["pilot/precision.csv"], "direction", "block", "size", "metric")
    check((len(perf), len(ctl), len(grouped), len(paired), len(precision)) == (12, 12, 240, 6, 36),
          "Diagnostic table sizes")
    endpoint_range = math.sqrt(fmean(
        (fmean((64 + abs(m + delta)) ** 2 for delta in (-16, 16)) / 512) ** 2
        for m in (-24, -8, 0, 8, 24)))
    widths = {"endpoint": endpoint_range, "change": 65, "order": 1}
    maxima = dict.fromkeys(SIZES, 0)
    for d, b in product(DIRECTIONS, BLOCKS):
        pieces = BLOCKS[:2] if b == "combined" else (b,)
        samples = []
        for part, cell, rep in product(pieces, range(15), range(4)):
            g = grouped[d, f"{part}_c{cell:02d}_r{rep}"]
            check(g["block"] == part and int(g["cell"]) == cell and int(g["replicate"]) == rep,
                  f"Wrong block or cell {g['group']}")
            samples.append(g)
        pair = paired[d, b]
        equal(pair["groups"], len(samples), (d, b))
        scores = {}
        for size in SIZES:
            key = d, b, size
            p, c = perf[key], ctl[key]
            equal(p["n_groups"], len(samples), key)
            equal(p["n_endpoints"], 2 * len(samples), key)
            for metric, width in widths.items():
                col = size + "_" + metric + ("" if metric == "order" else "_mse")
                values = [float(g[col]) for g in samples]
                mean = fmean(values)
                if metric == "order":
                    score = mean
                else:
                    equal(math.sqrt(mean), p["rmse" if metric == "endpoint" else "change_rmse"], key)
                    score = 1 - mean / (512 if metric == "endpoint" else 256)
                scores[size, metric] = score
                equal(score, p[metric], (*key, metric))
                row = precision[(*key, metric)]
                floor = float(calibration[size, d, metric]["floor"])
                n = first_multiple(width, score - floor)
                for field, val in (("mean", score), ("floor", floor), ("rms_width", width),
                                   ("first_measured", n), ("first_perfect", first_multiple(width, 1 - floor))):
                    equal(val, row[field], (*key, metric, field))
                if b == "combined":
                    maxima[size] = max(maxima[size], n)
            for g in samples:
                equal(float(g[size + "_amplitude_mse"]) + float(g[size + "_center_mse"]),
                      g[size + "_change_mse"], (*key, g["group"]))
            old = spec["parameters"][size][d]
            equal(c["old_active"], min(old["active"].values()), key)
            equal(c["active"], min(float(c["active_arm"]), float(c["active_radial"])), key)
            for name in CONTROLS:
                q = float(c[name + "_old_dev_q95"])
                equal(q, old["q95"][name], (*key, name))
                check(c[name + "_old_dev_calibrated"] == str(q < float(c["old_active"])) ==
                      str(old["calibrated"][name]), f"Tolerance {key} {name}")
                if name != "mirror":  # Mirror uses both endpoints, not the group mean or maximum.
                    equal(percentile(g[size + "_" + name + "_absolute"] for g in samples),
                          c[name + "_q95"], (*key, name))
                equal(float(c[name + "_q95"]) / float(c["active"]), c[name + "_fresh_ratio"], key)
        for metric in widths:
            equal(scores["n120", metric] - scores["n60", metric], pair[metric + "_difference"], (d, b))
        improved = sum(float(g["n120_change_mse"]) < float(g["n60_change_mse"]) for g in samples)
        equal(improved, pair["change_improved"], (d, b))
    for size, n in maxima.items():
        result = spec["comparison"]["by_size"][size]
        equal(n, result["conditional_N_at_pooled_means"], size)
        for stage, seconds, groups in (("primary", "main", 90), ("pilot", "pilot", 180)):
            equal(n * spec["ledger"][seconds] / (3600 * groups), result["one_layout_hours"][stage], size)
    return ctl, paired, maxima


def check_recurrence(tables, controls):
    scopes = index(tables["pilot/drift/scopes.csv"], "direction", "block", "control")
    pairs = index(tables["pilot/drift/pairs.csv"], "direction", "block", "control", "pair")
    check(len(scopes) == 18 and len(pairs) == 594, "Drift record counts")
    for key in product(DIRECTIONS, BLOCKS, CONTROLS):
        d, b, c = key
        rows = [pairs[(*key, str(i))] for i in range(33)]
        s = scopes[key]
        equal(s["full_ratio"], controls[d, b, "n120"][c + "_fresh_ratio"], key)
        for r in rows:
            equal(r["rows"], (120 if b == "combined" else 60) * (2 if c == "mirror" else 1), key)
            equal(r["large_full"], s["large_full"], key)
            equal(float(r["mean_term"]) + float(r["difference_term"]), r["half_mse"], key)
            equal(float(r["mean_term"]) - float(r["difference_term"]), r["product"], key)
            for metric, count, total in (("repeated_fraction", "repeated", "large_full"),
                                         ("same_fraction", "same_sign", "rows")):
                equal(float(r[count]) / int(r[total]), r[metric], key)
        for field in ("same_fraction", "repeated_fraction", "half_mse", "mean_term", "difference_term"):
            equal(rows[0][field], s["unmixed_" + field], key)
            equal(fmean(float(r[field]) for r in rows[1:]), s["mixed_" + field], key)


def verify(root=RESULTS):
    metadata = json.loads((root / "metrics.json").read_bytes())
    for name, expected in metadata["source_sha256"].items():
        path = BASE / name if name in ("behavior.py", "dataset.py") else BASE / "phase1" / name
        check(path.resolve().is_relative_to(BASE) and sha256(path.read_bytes()).hexdigest() == expected,
              f"Source mismatch {name}")
    tables = load_tables(root, metadata["tables"])
    site = selected_site(tables["site_grid.csv"])
    check(all(r["site"] == metadata["primary"]["selected"] for r in site.values()), "Selected site")
    check_dev(tables, site)
    calibration = check_nulls(tables, site)
    controls, paired, maxima = check_panels(tables, metadata["training_size"], calibration)
    check_recurrence(tables, controls)
    return metadata["primary"]["selected"], paired, controls, maxima


if __name__ == "__main__":
    winner, comparisons, controls, counts = verify()
    print(f"Verified {winner}, development outcomes, shuffle summaries and diagnostic comparisons.")
    for direction in DIRECTIONS:
        gains = [float(comparisons[direction, b]["change_difference"]) for b in BLOCKS]
        print(direction, "change R² differences for A, B and pooled", *(f"{x:+.4f}" for x in gains))
    print("Fixed-mean group counts for one hypothetical layout", counts)
    print("This checks archived summaries only. Neither official layout is evaluated.")
