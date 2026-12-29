import argparse

from .benchmark import run_sweep
from .circuits import NOISE_MODELS, memory_circuit
from .report import write_report

DEFAULT_DISTANCES = [3, 5, 7]
DEFAULT_ERROR_RATES = [0.002, 0.003, 0.004, 0.006, 0.008, 0.011, 0.015]


def build_parser():
    parser = argparse.ArgumentParser(prog="qec-bench", description="Surface-code memory decoding benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run a sweep and write results")
    run.add_argument("--distances", type=int, nargs="+", default=DEFAULT_DISTANCES)
    run.add_argument("--error-rates", type=float, nargs="+", default=DEFAULT_ERROR_RATES)
    run.add_argument("--shots", type=int, default=10_000, help="shots per point")
    run.add_argument("--rounds", type=int, help="syndrome rounds (default: distance)")
    run.add_argument("--noise", choices=NOISE_MODELS, default="circuit")
    run.add_argument("--seed", type=int, default=2026)
    run.add_argument("--out", default="results", help="output directory")
    return parser


def _print_point(point):
    for r in point:
        print(
            f"d={r.distance} p={r.p:<6g} {r.decoder:<6} failures={r.failures:<5} "
            f"per_round={r.logical_error_per_round:.2e} us/shot={r.decode_us_per_shot:.2f}",
            flush=True,
        )


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.shots < 1:
        parser.error("--shots must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if any(p <= 0 for p in args.error_rates):
        parser.error("--error-rates must be positive")

    distances = sorted(set(args.distances))
    error_rates = sorted(set(args.error_rates))
    # Reject bad input before spending time on the sweep.
    try:
        for d in distances:
            for p in error_rates:
                memory_circuit(d, p, args.rounds, args.noise)
    except ValueError as exc:
        parser.error(str(exc))

    results = run_sweep(
        distances, error_rates, args.shots, args.seed, args.rounds, args.noise, _print_point
    )
    config = {
        "distances": distances,
        "error_rates": error_rates,
        "shots": args.shots,
        "rounds": args.rounds if args.rounds is not None else "distance",
        "noise": args.noise,
        "seed": args.seed,
    }
    write_report(results, args.out, config)
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
