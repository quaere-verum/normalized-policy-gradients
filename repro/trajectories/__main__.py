"""Verify or simulate paired trajectories for the selected Gaussian-reward equilibria."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from repro.model import Evaluation, generate
from .study import (
    FAMILIES,
    MASTER_SEED,
    NORMALIZERS,
    REPS,
    RULES,
    SCHEDULE_EXPONENT,
    SCHEDULE_SCALE,
    T,
    atoms,
    geometry,
    select,
    simulate,
)
from .summary import SCHEDULES, STARTS, summarize

DATA = Path(__file__).resolve().parents[2] / "data"
DEFAULT_FLOWS = DATA / "fields" / "flows.csv.gz"
ARCHIVE = DATA / "trajectories"


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def select_cases(path, smoke, default_archive):
    rows = [
        r
        for r in read_csv(path)
        if 24 <= int(r["seed"]) <= 223
        and float(r["ridge_multiplier"]) == 0.001
        and r["sharing"] in FAMILIES
        and r["method"] in NORMALIZERS
    ]
    if not smoke or default_archive:
        identities = {
            (int(r["seed"]), r["sharing"], r["method"], float(r["concentration"])) for r in rows
        }
        expected = set(product(range(24, 224), FAMILIES, NORMALIZERS, (0, 2, 8)))
        if identities != expected or len(rows) != len(expected):
            raise ValueError(
                "Full selection requires all 2,400 shared-feature primary trajectories"
            )
    selected = select(rows)
    if smoke:
        if default_archive:
            ids = {"112_shared1_sample_score_c2", "220_shared2_state_trace_c0"}
            selected = [case for case in selected if case["case_id"] in ids]
        else:
            # Select one available case in each dimension, preferring smaller state spaces.
            selected = [
                min(group, key=lambda c: (c["seed"] % 4, c["case_id"]))
                for family in FAMILIES
                if (group := [c for c in selected if c["sharing"] == family])
            ]
    elif len(selected) != 16 or len({c["seed"] for c in selected}) != 16:
        raise ValueError("Expected 16 equilibria in distinct MDPs")
    if not selected:
        raise ValueError("No attracting equilibria available for the trajectory experiment")
    return selected


def verify(cases, output):
    with (ARCHIVE / "calibrations.json").open(encoding="utf-8") as stream:
        stored = {c["case_id"]: c for c in json.load(stream)}
    if {c["case_id"] for c in cases} != set(stored):
        raise ValueError("Selected equilibria disagree with the archived case identifiers")
    verified = []
    for index, case in enumerate(cases, 1):
        ref = stored[case["case_id"]]
        for name in ("rank", "target_quantile", "epsilon", "spectral_abscissa", "theta_star"):
            np.testing.assert_allclose(case[name], ref[name], rtol=2e-12, atol=1e-14)
        geom = {key: ref[key] for key in ("r", "ray", "radius_source")}
        np.testing.assert_allclose(np.linalg.norm(geom["ray"]), 1, atol=1e-12, rtol=0)
        if geom["r"] <= 0 or geom["radius_source"] not in ("radial_boundary", "isolated_roots"):
            raise ValueError("Invalid archived observation radius")
        measured = geometry(case, geom)
        for name in ("H", "noise_cov"):
            np.testing.assert_allclose(measured[name], ref[name], rtol=2e-10, atol=1e-13)
        for key, plan in measured["plans"].items():
            for name in ("x", "j0", "target_ratio", "eta", "kl"):
                np.testing.assert_allclose(
                    plan[name], ref["plans"][key][name], atol=1e-16, rtol=2e-9
                )
        verified.append(measured)
        print(
            f"[{index}/{len(cases)}] Recomputed local covariance and matched KL for {case['case_id']}",
            flush=True,
        )
    summarize(verified, read_csv(ARCHIVE / "runs.csv.gz"), T, REPS, output, check_paper=True)
    saved = read_csv(ARCHIVE / "case_results.csv")
    computed = read_csv(output / "case_results.csv")
    if len(saved) != len(computed):
        raise ValueError("Case-level table has the wrong number of settings")
    labels = {"case_id", "family", "rule", "schedule", "start"}
    for expected, actual in zip(saved, computed):
        for key, text in expected.items():
            if key in labels or not text:
                if text != actual[key]:
                    raise ValueError(f"Mismatch in case-level output for {key}")
            else:
                np.testing.assert_allclose(float(text), float(actual[key]), rtol=2e-9, atol=1e-16)


def generate_one(job):
    case, steps, replicates = job
    started = perf_counter()
    label = case["case_id"]
    print(f"{label}: locating observation radius", flush=True)
    spec = geometry(case)
    print(
        f"{label}: r={spec['r']:.8g}, geometry and calibration took {perf_counter()-started:.1f}s",
        flush=True,
    )
    records = []
    for index, (schedule, start) in enumerate(product(SCHEDULES, STARTS), 1):
        sample = simulate(spec, schedule, start, steps, replicates)
        if steps == 64:
            verify_short_paths(spec, schedule, start, sample, steps)
        records.extend(sample)
        print(
            f"{label}: {index}/4 settings complete ({schedule}, {start}); {perf_counter()-started:.1f}s",
            flush=True,
        )
    return spec, records


def verify_short_paths(spec, schedule, start, sample, steps):
    """Check the first replicate against independent, uncompiled Bellman enumeration."""
    problem, _, _ = generate(spec["seed"], spec["sharing"])
    root = np.asarray(spec["theta_star"])
    kind = NORMALIZERS.index(spec["method"])
    plan = spec["plans"][f"{schedule}_{start}"]
    key = [
        MASTER_SEED,
        spec["seed"],
        len(root),
        kind,
        int(spec["concentration"]),
        int(schedule == "constant"),
        int(start == "root"),
        0,
    ]
    uniforms = np.random.default_rng(np.random.SeedSequence(key)).random(steps)
    for method, rule, initial_step in zip(RULES, (kind, 2, 3), plan["eta"]):
        parameter = np.asarray(plan["x"]).copy()
        exit_time = steps + 1
        for index, uniform in enumerate(uniforms):
            reference = Evaluation(problem, parameter)
            draw = min(np.searchsorted(np.cumsum(reference.w), uniform), len(reference.w) - 1)
            rate = (
                initial_step
                if schedule == "constant"
                else initial_step * (1 + index / SCHEDULE_SCALE) ** -SCHEDULE_EXPONENT
            )
            parameter += rate * atoms(reference, rule, spec["epsilon"])[draw]
            if np.linalg.norm(parameter - root) >= spec["r"]:
                exit_time = min(exit_time, index + 1)
        record = next(r for r in sample if r["method"] == method and r["replicate"] == 0)
        np.testing.assert_allclose(
            parameter, json.loads(record["theta_terminal"]), atol=5e-10, rtol=5e-11
        )
        if exit_time != record["first_neighborhood_exit"]:
            raise ValueError(
                f"Reference path gave a different first exit for {spec['case_id']}/{method}"
            )


def experiment(cases, smoke, output, workers):
    steps, replicates = (64, 2) if smoke else (T, REPS)
    jobs = [(case, steps, replicates) for case in cases]
    print(
        f"Simulating {len(cases)} cases, {steps:,} updates per run, {replicates} paired replicates "
        f"per schedule and start, {workers} worker(s). First run includes Numba compilation.",
        flush=True,
    )
    if workers == 1:
        results = [generate_one(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(generate_one, jobs))
    specs = [spec for spec, _ in results]
    records = [row for _, group in results for row in group]
    (output / "calibrations.json").write_text(
        json.dumps(specs, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with gzip.open(output / "runs.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summarize(specs, records, steps, replicates, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "smoke", "full"))
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for this component's results"
    )
    parser.add_argument(
        "--flows",
        type=Path,
        default=DEFAULT_FLOWS,
        help="Fitted flows.csv or flows.csv.gz from the fields component",
    )
    parser.add_argument("--workers", type=int, default=1, help="Worker processes for smoke/full")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output.resolve().is_relative_to(DATA.resolve()):
        parser.error("Choose an output directory outside the bundled input data")
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    cases = select_cases(
        args.flows, args.mode == "smoke", args.flows.resolve() == DEFAULT_FLOWS.resolve()
    )
    if args.mode == "verify":
        verify(cases, args.output)
    else:
        experiment(cases, args.mode == "smoke", args.output, args.workers)
    print(
        f"{args.mode} completed in {perf_counter()-started:.1f}s. Outputs: {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
