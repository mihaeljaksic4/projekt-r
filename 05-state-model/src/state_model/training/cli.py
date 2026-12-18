import argparse
import json
from pathlib import Path

from .baum_welch import fit
from .data import load_omen_csv
from .initialization import initialize_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Masked Gaussian HMM training")
    parser.add_argument("--csv", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument(
        "--covariance-shrinkage",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--window",
        type=int,
        default=30,
    )
    args = parser.parse_args()

    recordings = [
        load_omen_csv(path, slope_window_seconds=args.window) for path in args.csv
    ]
    sequences = [recording.features for recording in recordings]
    initial = initialize_model(sequences, model_version="exploratory-v1")
    initial.metadata["slope_window_seconds"] = args.window
    trained = fit(
        initial,
        sequences,
        iterations=args.iterations,
        covariance_shrinkage=args.covariance_shrinkage,
    )
    trained.artifact.save(args.out)

    report = {
        "log_likelihood": trained.log_likelihood,
        "state_occupancy": trained.occupancy,
        "covariance_shrinkage": args.covariance_shrinkage,
        "recordings": [
            {"csv": str(path), **recording.quality_report()}
            for path, recording in zip(args.csv, recordings)
        ],
    }
    args.out.with_suffix(".training.json").write_text(json.dumps(report, indent=2))
    print(f"Model saved to {args.out} ({len(recordings)} independent recordings)")


if __name__ == "__main__":
    main()
