"""Run with python -m bankruptcy_prediction from the repository root."""

import argparse
from pathlib import Path

import joblib

from .data import load_test
from .models import ALL_MODELS, DEFAULT_MODELS
from .workflow import run_experiment, write_predictions


def main():
    parser = argparse.ArgumentParser(description="Company bankruptcy ML project")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Compare, evaluate, refit, and predict")
    run.add_argument("--train", default="data/raw/train.csv")
    run.add_argument("--test", default="data/raw/test.csv")
    run.add_argument("--output", default="results")
    run.add_argument("--model-dir", default="models")
    run.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS),
                     help="Model names, or 'all' for the 15 built-in candidates")
    run.add_argument("--cv-folds", type=int, default=3)
    run.add_argument("--holdout-size", type=float, default=0.2)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--tune", action="store_true", help="Enable compact development CV grids")
    run.add_argument("--no-plots", action="store_true")
    predict = commands.add_parser("predict", help="Apply a saved pipeline to an unlabeled CSV")
    predict.add_argument("--model", default="models/best_pipeline.joblib")
    predict.add_argument("--test", default="data/raw/test.csv")
    predict.add_argument("--output", default="results/test_predictions.csv")
    args = parser.parse_args()
    if args.command == "predict":
        # Only load model files from a trusted source: joblib uses pickle.
        model = joblib.load(args.model)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        frame = write_predictions(model, load_test(args.test), args.output)
        print(f"Wrote {len(frame)} predictions to {args.output}")
        return
    names = list(ALL_MODELS) if args.models == ["all"] else args.models
    unknown = set(names) - set(ALL_MODELS) - {"xgboost"}
    if unknown:
        parser.error(f"Unknown models: {sorted(unknown)}. Available: {ALL_MODELS}, xgboost")
    run_experiment(
        args.train, args.test, args.output, args.model_dir, names,
        args.cv_folds, args.holdout_size, args.seed, args.tune, not args.no_plots,
    )


if __name__ == "__main__":
    main()
