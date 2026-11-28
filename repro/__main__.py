"""Verify the paper's results, exercise a reduced simulation, or reproduce all experiments."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parent.parent


def write_protocol(output, mode):
    from repro.bounds.constructed import CASE_NAMES, HORIZON, REPLICATES, STEPS
    from repro.trajectories.study import REPS, SCHEDULE_EXPONENT, SCHEDULE_SCALE, T, TARGET_RATIOS

    records = (ROOT / "data" if mode == "verify" else output) / "trajectories" / "calibrations.json"
    with records.open(encoding="utf-8") as stream:
        count = len(json.load(stream))
    steps = ",".join(f"{value:g}" for value in STEPS)
    horizons = [f"{value:,}".replace(",", "{,}") for value in (T, HORIZON)]
    rows = [
        r"\begin{tabular}{@{}lll@{}}",
        r"\toprule",
        r" & Unmodified Gaussian rewards & Constructed rewards\\",
        r"\midrule",
        rf"Equilibria & {count} & {len(CASE_NAMES)}\\",
        rf"Runs per setting & {REPS} & {REPLICATES}\\",
        r"Initialization & Equilibrium, offset $r/2$ & Equilibrium\\",
        rf"Constant step & $\chi(\eta)={TARGET_RATIOS['constant']:.2f}$ & $\eta\in\{{{steps}\}}$\\",
        rf"Diminishing step & $\eta_0(1+t/{SCHEDULE_SCALE})^{{-{SCHEDULE_EXPONENT:g}}}$, "
        rf"$\chi(\eta_0)={TARGET_RATIOS['diminishing']:.2f}$ & ---\\",
        rf"Horizon & \({horizons[0]}\) & \({horizons[1]}\)\\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    (output / "protocol.tex").write_text("\n".join(rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "smoke", "full"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1, help="Trajectory simulation processes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output.resolve()
    if output.is_relative_to(ROOT / "data"):
        parser.error("Choose an output directory outside the archived data.")
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    start = perf_counter()

    def run(label, arguments):
        stage = perf_counter()
        print(f"\nStarting {label} ({args.mode})", flush=True)
        subprocess.run([sys.executable, "-u", "-m", *arguments], cwd=ROOT, env=env, check=True)
        print(f"Finished {label} in {perf_counter() - stage:.1f}s", flush=True)

    run("analytical checks", ["unittest", "discover", "-s", "tests", "-v"])
    for component in ("bounds", "fields", "trajectories"):
        options = [f"repro.{component}", args.mode, "--output", str(output / component)]
        if component == "trajectories" and args.mode != "verify":
            options.extend(
                ["--flows", str(output / "fields" / "flows.csv.gz"), "--workers", str(args.workers)]
            )
        run(component, options)
    if args.mode != "smoke":
        write_protocol(output, args.mode)
    print(
        f"\n{args.mode} completed in {perf_counter() - start:.1f}s. Results in {output}", flush=True
    )


if __name__ == "__main__":
    main()
