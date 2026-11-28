"""Reconstruct Table 1 and case-level diagnostics from terminal parameters and first exits."""

import csv
from collections import defaultdict
from itertools import product
import json
import math
from statistics import mean, median, stdev

import numpy as np
from scipy.special import softmax

from repro.model import generate, objectives
from .study import RULES

SCHEDULES = ("constant", "diminishing")
STARTS = ("root", "offset")
CONTRASTS = ("vs_pg", "vs_natural")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def case_statistics(case, records, steps, replicates):
    problem, _, _ = generate(case["seed"], case["sharing"])
    coords = np.array([json.loads(r["theta_terminal"]) for r in records])
    policies = softmax(np.einsum("nd,sad->nsa", coords, problem.features), axis=-1)
    returns = np.array([float(r["J_terminal"]) for r in records])
    np.testing.assert_allclose(objectives(problem, policies), returns, rtol=0, atol=4e-12)
    span = float(np.ptp(problem.reward))
    if span <= 0:
        raise ValueError("One-step reward span must be positive")
    distances = np.linalg.norm(coords - np.asarray(case["theta_star"]), axis=1) / case["r"]
    triples = {}
    for r, value, distance in zip(records, returns, distances):
        key = (r["schedule"], r["start"], int(r["replicate"]), r["method"])
        first_exit = int(r["first_neighborhood_exit"])
        if key in triples or not (1 <= first_exit <= steps + 1):
            raise ValueError(f"Duplicate trajectory or invalid first exit: {key}")
        if first_exit > steps and distance >= 1:
            raise ValueError(f"Resident trajectory ended outside its observation ball: {key}")
        triples[key] = (float(value), float(distance), first_exit)
    if set(triples) != set(product(SCHEDULES, STARTS, range(replicates), RULES)):
        raise ValueError(f"Incomplete trajectory grid for {case['case_id']}")
    result = []
    for schedule, start in product(SCHEDULES, STARTS):
        plan = case["plans"][f"{schedule}_{start}"]
        normalized, pg, natural = (
            [triples[schedule, start, j, method] for j in range(replicates)] for method in RULES
        )
        resident_distances = [
            distance for _, distance, first_exit in normalized if first_exit > steps
        ]
        row = dict(
            case_id=case["case_id"],
            seed=case["seed"],
            family=case["sharing"],
            rule=case["method"],
            concentration=case["concentration"],
            schedule=schedule,
            start=start,
            replicates=replicates,
            horizon=steps,
            radius=case["r"],
            chi=plan["target_ratio"],
            eta_normalized=plan["eta"][0],
            eta_pg=plan["eta"][1],
            eta_natural=plan["eta"][2],
            kl_normalized=plan["kl"][0],
            kl_pg=plan["kl"][1],
            kl_natural=plan["kl"][2],
            no_exit=len(resident_distances),
            end_within=sum(d < 1 for _, d, _ in normalized),
            median_resident_distance=median(resident_distances) if resident_distances else None,
        )
        for label, baseline in zip(CONTRASTS, (pg, natural)):
            differences = [a[0] - b[0] for a, b in zip(normalized, baseline)]
            row[label] = mean(differences)
            row[f"{label}_scaled"] = row[label] / span
        result.append((row, resident_distances))
    return result


def latex_table(pooled):
    lines = [
        r"\begin{tabular}{@{}llcccrr@{}}",
        r"\toprule",
        r" & & & & & \multicolumn{2}{c@{}}{Paired return difference}\\",
        r"\cmidrule(l){6-7}",
        r"Schedule & Start & No exit & End within $r$ & Median distance$/r$ & vs.\ PG & vs.\ natural \\",
        r"\midrule",
    ]
    for row in pooled:
        start = "Equilibrium" if row["start"] == "root" else r"Offset $r/2$"
        cells = [
            row["schedule"].title(),
            start,
            f"{row['no_exit']}/{row['replicates']}",
            f"{row['end_within']}/{row['replicates']}",
        ]
        med = row["median_resident_distance"]
        cells.append("--" if med is None else f"{med:.3f}")
        for label in CONTRASTS:
            se = row[f"{label}_cluster_se"]
            text = f"{row[label]:.3f}" if se is None else rf"{row[label]:.3f}\pm{se:.3f}"
            cells.append(rf"\({text}\)")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def summarize(cases, records, steps, replicates, output, check_paper=False):
    by_case = defaultdict(list)
    for row in records:
        by_case[row["case_id"]].append(row)
    case_ids = {case["case_id"] for case in cases}
    if set(by_case) != case_ids or len(case_ids) != len(cases):
        raise ValueError("The case and trajectory identifiers do not match")
    by_setting = defaultdict(list)
    rows = []
    for case in cases:
        results = case_statistics(case, by_case[case["case_id"]], steps, replicates)
        for row, distances in results:
            by_setting[row["schedule"], row["start"]].append((row, distances))
            rows.append(row)
    pooled = []
    for schedule, start in product(SCHEDULES, STARTS):
        setting = by_setting[schedule, start]
        groups = [row for row, _ in setting]
        retained = [d for _, distances in setting for d in distances]
        row = dict(
            schedule=schedule,
            start=start,
            cases=len(groups),
            replicates=replicates * len(groups),
            no_exit=len(retained),
            end_within=sum(g["end_within"] for g in groups),
            median_resident_distance=median(retained) if retained else None,
        )
        for label in CONTRASTS:
            values = [g[label] for g in groups]
            row[label] = mean(values)
            row[f"{label}_cluster_se"] = (
                stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
            )
            row[f"{label}_scaled"] = mean(g[f"{label}_scaled"] for g in groups)
        pooled.append(row)
    initial_kl = [r["kl_normalized"] for r in rows]
    no_exits = sorted(row["no_exit"] for row, _ in by_setting["constant", "root"])
    diagnostics = dict(
        cases=len(cases),
        paired_replicates=len(records) // 3,
        horizon=steps,
        initial_kl_min=min(initial_kl),
        initial_kl_median=median(initial_kl),
        initial_kl_max=max(initial_kl),
        constant_root_no_exit_counts=no_exits,
        max_relative_kl_matching_error=max(
            abs(r[col] / r["kl_normalized"] - 1) for r in rows for col in ("kl_pg", "kl_natural")
        ),
    )
    if diagnostics["max_relative_kl_matching_error"] >= 2e-9:
        raise ValueError("Initial expected KL differs across methods")
    if check_paper:
        if [r["no_exit"] for r in pooled] != [437, 434, 451, 439] or no_exits != [0, 0, 21] + [
            32
        ] * 13:
            raise ValueError("No-exit counts disagree with Table 1 or its case-level decomposition")
        if [r["end_within"] for r in pooled] != [475, 477, 477, 474]:
            raise ValueError("Terminal residence counts disagree with Table 1")
        np.testing.assert_allclose(
            [r["median_resident_distance"] for r in pooled],
            [0.067, 0.097, 0.031, 0.059],
            atol=0.0005,
            rtol=0,
        )
        measured = [
            [r["vs_pg"], r["vs_pg_cluster_se"], r["vs_natural"], r["vs_natural_cluster_se"]]
            for r in pooled
        ]
        np.testing.assert_allclose(
            measured,
            [
                [-0.115, 0.028, -0.131, 0.052],
                [-0.098, 0.029, -0.147, 0.051],
                [-0.084, 0.027, -0.077, 0.025],
                [-0.067, 0.023, -0.095, 0.029],
            ],
            atol=0.0005,
            rtol=0,
        )
        deficits = [-100 * r[f"{col}_scaled"] for r in pooled for col in CONTRASTS]
        np.testing.assert_allclose([min(deficits), max(deficits)], [2.2, 4.7], atol=0.05, rtol=0)
        np.testing.assert_allclose(
            [min(initial_kl), max(initial_kl)], [1.111952158e-9, 2.036138927], rtol=1e-8
        )
    write_csv(output / "case_results.csv", rows)
    write_csv(output / "table1.csv", pooled)
    (output / "table1.tex").write_text(latex_table(pooled), encoding="utf-8")
    (output / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Reconstructed {len(records):,} terminal Bellman returns and {len(rows)} case settings. "
        f"Initial expected KL ranged from {min(initial_kl):.6g} to {max(initial_kl):.6g}.",
        flush=True,
    )
