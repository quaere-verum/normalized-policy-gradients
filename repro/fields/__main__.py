"""Run the Gaussian reward and equilibrium reproduction stages."""

import argparse
import os
from pathlib import Path
from time import perf_counter

# The original small Bellman systems used one BLAS thread.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from numpy.testing import assert_allclose
from threadpoolctl import threadpool_limits

from .generation import ARCHIVE, KEY, generate_stage, read
from .flow_math import make_case
from .flows import analyze
from .verification import check, results


def smoke(output):
    generated = {
        stage: generate_stage(stage, output, [24, 220]) for stage in ("gaussian", "paired", "flows")
    }
    for stage, frame in generated.items():
        archived = read(stage)
        keys = KEY + (["ridge_multiplier"] if stage == "flows" else [])
        observed = frame.set_index(keys).sort_index()
        reference = archived[archived.seed.isin([24, 220])].set_index(keys).sort_index()
        check(observed.index.equals(reference.index), f"Different {stage} smoke policy keys.")
        if stage == "flows":
            for field in ("termination", "certified"):
                check(observed[field].equals(reference[field]), f"{field} differs in smoke flows.")
            for field in ("epsilon", "fisher_gradient", "spectral_abscissa"):
                focus = observed.certified.eq(1)
                assert_allclose(
                    observed.loc[focus, field], reference.loc[focus, field], rtol=1e-6, atol=1e-10
                )
        else:
            fields = (
                ["probability", "gradient_dot_field", "reversal"]
                if stage == "gaussian"
                else ["q_independent", "cross_state_term", "L_independent", "descent_independent"]
            )
            assert_allclose(observed[fields], reference[fields], rtol=1e-8, atol=2e-12)
        print(
            f"Compared {len(frame)} independently regenerated {stage} rows to the archive.",
            flush=True,
        )

    print(
        "Testing 50-digit refinement and forward continuation for a time-limit endpoint.",
        flush=True,
    )
    case = make_case(144, "shared2", 0)
    row = analyze(case, "state_trace", 1e-3)
    archived = read("flows")
    reference = archived.query(
        "seed == 144 and sharing == 'shared2' and concentration == 0 and "
        "method == 'state_trace' and ridge_multiplier == 0.001"
    ).iloc[0]
    check(
        row["termination"] == "horizon" and row["extension_pass"] == 1 and row["certified"] == 1,
        "The two-dimensional time-limit trajectory failed continuation.",
    )
    assert_allclose(row["spectral_abscissa"], reference.spectral_abscissa, rtol=2e-7, atol=1e-8)
    print("The time-limit trajectory approached its refined 2D equilibrium.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["verify", "smoke", "full", "gaussian", "paired", "flows", "summarize"]
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--input", type=Path, help="For summarize: directory of complete generated field tables."
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() == ARCHIVE.resolve():
        parser.error("Choose an output directory separate from the release inputs.")
    if args.input and args.command != "summarize":
        parser.error("--input is used by summarize.")
    start = perf_counter()
    with threadpool_limits(limits=1):
        if args.command == "verify":
            results(ARCHIVE, args.output)
        elif args.command == "smoke":
            smoke(args.output)
        elif args.command == "full":
            for stage in ("gaussian", "paired", "flows"):
                generate_stage(stage, args.output)
            results(args.output, args.output)
        elif args.command == "summarize":
            results(args.input or ARCHIVE, args.output, verify=False)
        else:
            generate_stage(args.command, args.output)
    print(f"{args.command} completed in {perf_counter()-start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
