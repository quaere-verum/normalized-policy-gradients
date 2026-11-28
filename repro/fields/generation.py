"""Generate the frozen-policy and mean-field data used in Figure 2."""

import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from repro.model import CONCENTRATIONS, REGIMES, Evaluation, generate
from .flow_math import make_case
from .flows import analyze
from .gaussian import METHODS, policy_rows
from .sharing import analyze_pair, check_reference, make_pair

ARCHIVE = Path(__file__).resolve().parents[2] / "data" / "fields"
SEEDS = range(24, 224)
SHARED = ("shared1", "shared2")
PRIMARY = 1e-3
KEY = ["seed", "sharing", "concentration", "method"]
COLUMNS = {
    "gaussian": KEY
    + [
        "states",
        "actions",
        "epsilon_multiplier",
        "epsilon",
        "eigenvalues",
        "probability",
        "gradient_dot_field",
        "reversal",
    ],
    "paired": KEY
    + [
        "epsilon_multiplier",
        "cross_state_term",
        "L_independent",
        "q_independent",
        "descent_independent",
        "spectrum_independent",
        "sign_tolerance_shared",
        "sign_tolerance_independent",
    ],
    "flows": KEY
    + [
        "ridge_multiplier",
        "epsilon",
        "id_rank",
        "termination",
        "candidate",
        "certified",
        "certified_1e2",
        "theta_star",
        "root_residual",
        "bellman_residual",
        "root_min_prob",
        "fisher_gradient",
        "spectral_abscissa",
        "jacobian_error",
        "extension_pass",
        "extension_distance",
    ],
}


def read(stage, directory=ARCHIVE):
    return pd.read_csv(directory / f"{stage}.csv.gz", float_precision="round_trip")


def progress(label, index, total, start):
    if index == 1 or index % 10 == 0 or index == total:
        elapsed = perf_counter() - start
        print(
            f"{label}: {index}/{total}, {elapsed:.1f}s elapsed, "
            f"{elapsed * (total - index) / index:.1f}s estimated remaining.",
            flush=True,
        )


def gaussian_seed(seed):
    for family in REGIMES:
        problem, unit, _ = generate(seed, family)
        for concentration in CONCENTRATIONS:
            yield from policy_rows(
                Evaluation(problem, unit * concentration), seed, family, concentration
            )


def paired_seed(seed):
    for family in SHARED:
        for concentration in CONCENTRATIONS:
            pair = make_pair(seed, family, concentration)
            check_reference(pair)
            for method in METHODS:
                row = analyze_pair(pair, method, PRIMARY)
                row["spectrum_independent"] = json.dumps(row["spectrum_independent"])
                yield dict(
                    seed=seed,
                    sharing=family,
                    concentration=concentration,
                    method=method,
                    epsilon_multiplier=PRIMARY,
                    **row,
                )


def flow_seed(seed):
    for family in REGIMES:
        multipliers = (PRIMARY, 0.0, 1e-4, 1e-2) if family in SHARED else (PRIMARY,)
        for concentration in CONCENTRATIONS:
            case = make_case(seed, family, concentration)
            for multiplier in multipliers:
                for method in METHODS:
                    yield dict(
                        seed=seed,
                        sharing=family,
                        concentration=concentration,
                        **analyze(case, method, multiplier),
                    )


def generate_stage(stage, output, seeds=SEEDS):
    start = perf_counter()
    print(f"Generating {stage} from the model, {len(seeds)} MDP(s).", flush=True)
    generate_seed = {"gaussian": gaussian_seed, "paired": paired_seed, "flows": flow_seed}[stage]
    rows = []
    for index, seed in enumerate(seeds, 1):
        rows.extend(generate_seed(seed))
        progress(stage, index, len(seeds), start)
    frame = pd.DataFrame(rows, columns=COLUMNS[stage])
    path = output / f"{stage}.csv.gz"
    temporary = path.with_suffix(".partial.gz")
    frame.to_csv(
        temporary, index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0}
    )
    temporary.replace(path)
    return frame
