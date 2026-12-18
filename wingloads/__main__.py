"""Command-line entry point. Prints aggregate errors only."""

import argparse
from pathlib import Path

import pandas as pd

from .data import assemble, read_records
from .demo import demo_batches
from .experiments import compare_borders, compare_models
from .metrics import score_groups, summarize
from .models import fit_predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("demo", help="Run the independent toy example")
    for action, text in (
        ("evaluate", "Score fixed Ridge and CatBoost models"),
        ("compare", "Run the four-model development benchmark"),
        ("borders", "Compare two CatBoost quantization schemes"),
    ):
        command = sub.add_parser(action, help=text)
        command.add_argument("root", type=Path, help="Local dataset root")
        if action == "compare":
            command.add_argument("--folds", type=int, help="GroupKFold instead of LOGO")
    args = parser.parse_args()
    if args.action == "demo":
        print("SYNTHETIC EXAMPLE | RMSE in arbitrary dimensionless units")
    else:
        print("LOCAL DATA | RMSE as a fraction of the common moment reference")
    print("Peak errors are fractions of each group's measured maximum.")
    if args.action == "compare":
        print(compare_models(args.root / "development", folds=args.folds).to_string(index=False))
        return
    if args.action == "borders":
        print(compare_borders(args.root / "development").to_string(index=False))
        return
    if args.action == "demo":
        train, test = demo_batches()
        methods = ("ridge", "demo")
    else:
        train = assemble(read_records(args.root / "development"))
        test = assemble(read_records(args.root / "holdout"))
        methods = ("ridge", "refined")
    rows = {}
    for model in methods:
        prediction = fit_predict(train, test, model)
        rows["Ridge" if model == "ridge" else "CatBoost"] = summarize(score_groups(test, prediction))
    print(pd.DataFrame(rows).T.round(5).to_string())


if __name__ == "__main__":
    main()
