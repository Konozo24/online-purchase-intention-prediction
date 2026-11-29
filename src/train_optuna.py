"""Train the shared Optuna baseline (models/optuna_all.py) for all four workstreams, on the same split as train.py.

    python -m src.train_optuna              tuned + ensemble of every workstream
    python -m src.train_optuna m2           one workstream
    python -m src.train_optuna m2 tuned     one tier

Saved as mX_tuned_optuna / mX_ensemble_optuna, so members can compare their own tuning method (in their models/mX
file, trained with src.train) against the same Optuna search.
Scores go to results/optuna_baseline.csv, next to each member's own results/mX_*.csv.
"""

import argparse

from src import config
from src.data import split
from src.features import build_features

if __name__ == "__main__":
    # Import via the package, so saved models reference src.train.business_cost and app.py can load them
    from models.optuna_all import BUILDS
    from src.train import run, save_results

    parser = argparse.ArgumentParser(description="Train the shared Optuna baseline and record its test scores.")
    parser.add_argument("workstream", nargs="?", choices=BUILDS, help="train one workstream only")
    parser.add_argument("tier", nargs="?", choices=["tuned", "ensemble"], help="train one tier only")
    args = parser.parse_args()
    config.SAVED_DIR.mkdir(parents=True, exist_ok=True)
    X_tr, X_te, y_tr, y_te = split(*build_features())
    res = run(
        X_tr,
        X_te,
        y_tr,
        y_te,
        only=args.workstream,
        tier=args.tier,
        save_dir=config.SAVED_DIR,
        builds=BUILDS,
        suffix="_optuna",
    )
    print(res)
    save_results(res, config.OPTUNA_RESULTS_CSV)
    print(f"Updated {config.OPTUNA_RESULTS_CSV}")
