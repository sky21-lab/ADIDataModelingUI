"""
Operation 2: Hyperparameter Tuning with Scikit-learn Pipeline
==============================================================
Builds and tunes regression pipelines for each S-parameter target column
(S11_Mag_dB, S11_Phase_deg, S21_Mag_dB, S21_Phase_deg, …).

Pipeline stages:
  1. StandardScaler           – feature scaling
  2. PolynomialFeatures       – interaction/polynomial expansion (tunable degree)
  3. Regressor                – selectable from ALL scikit-learn regressors

Grid search / random search is performed with cross-validation.
Best models + their metadata are saved to 'Models/' directory as .pkl files.

Usage:
    python op2_hyperparameter_tuning.py [--component ADPA9005AEHZ]
                                        [--targets S21_Mag_dB S21_Phase_deg ...]
                                        [--search {grid,random}]
                                        [--cv 5]
                                        [--n_iter 50]
                                        [--n_jobs -1]
"""

# ---------------------------------------------------------------------------
# Standard Library
# ---------------------------------------------------------------------------
import argparse
import json
import logging
import pickle
import sys
import time
import warnings
from pathlib import Path

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

# Pipeline building blocks
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

# Model selection
from sklearn.model_selection import (
    KFold,
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
)
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ---- All scikit-learn regressors -------------------------------------------
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge,
    HuberRegressor, Lars, LassoLars, OrthogonalMatchingPursuit,
    ARDRegression, SGDRegressor, PassiveAggressiveRegressor,
    TheilSenRegressor, RANSACRegressor, TweedieRegressor,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    ExtraTreesRegressor, AdaBoostRegressor, BaggingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.cross_decomposition import PLSRegression

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR     = Path(__file__).resolve().parent
MERGED_DIR   = BASE_DIR / "MergedData"
MODELS_DIR   = BASE_DIR / "Models"
RESULTS_FILE = MODELS_DIR / "tuning_results.csv"

# ---------------------------------------------------------------------------
# Feature and target columns
# ---------------------------------------------------------------------------
FEATURE_COLS = ["Frequency_GHz", "temperature_C"]
ALL_TARGET_COLS = [
    "S11_Mag_dB", "S11_Phase_deg",
    "S21_Mag_dB", "S21_Phase_deg",
    "S12_Mag_dB", "S12_Phase_deg",
    "S22_Mag_dB", "S22_Phase_deg",
]

# ---------------------------------------------------------------------------
# Registry of all regressors and their hyperparameter grids
# ---------------------------------------------------------------------------
def build_regressor_registry() -> dict:
    """
    Returns a dict:
       regressor_name -> {
           "estimator": <instance>,
           "param_grid": { pipeline-prefixed params }  # for GridSearch
           "param_dist": { pipeline-prefixed params }  # for RandomSearch
       }
    """
    reg = {}

    # ---- Linear family -------------------------------------------------- #
    reg["LinearRegression"] = {
        "estimator": LinearRegression(),
        "param_grid": {"regressor__fit_intercept": [True, False]},
        "param_dist": {"regressor__fit_intercept": [True, False]},
    }
    reg["Ridge"] = {
        "estimator": Ridge(),
        "param_grid": {
            "poly__degree": [1, 2, 3],
            "regressor__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        },
        "param_dist": {
            "poly__degree": [1, 2, 3],
            "regressor__alpha": np.logspace(-3, 3, 50),
        },
    }
    reg["Lasso"] = {
        "estimator": Lasso(max_iter=5000),
        "param_grid": {
            "poly__degree": [1, 2],
            "regressor__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0],
        },
        "param_dist": {
            "poly__degree": [1, 2],
            "regressor__alpha": np.logspace(-4, 1, 40),
        },
    }
    reg["ElasticNet"] = {
        "estimator": ElasticNet(max_iter=5000),
        "param_grid": {
            "poly__degree": [1, 2],
            "regressor__alpha": [0.001, 0.01, 0.1, 1.0],
            "regressor__l1_ratio": [0.1, 0.5, 0.9],
        },
        "param_dist": {
            "poly__degree": [1, 2],
            "regressor__alpha": np.logspace(-3, 1, 30),
            "regressor__l1_ratio": np.linspace(0.1, 0.9, 9),
        },
    }
    reg["BayesianRidge"] = {
        "estimator": BayesianRidge(),
        "param_grid": {
            "poly__degree": [1, 2, 3],
            "regressor__alpha_1": [1e-6, 1e-4],
            "regressor__lambda_1": [1e-6, 1e-4],
        },
        "param_dist": {
            "poly__degree": [1, 2, 3],
            "regressor__alpha_1": np.logspace(-7, -3, 20),
            "regressor__lambda_1": np.logspace(-7, -3, 20),
        },
    }
    reg["ARDRegression"] = {
        "estimator": ARDRegression(),
        "param_grid": {
            "poly__degree": [1, 2],
            "regressor__alpha_1": [1e-6, 1e-4],
        },
        "param_dist": {
            "poly__degree": [1, 2],
            "regressor__alpha_1": np.logspace(-7, -3, 20),
        },
    }
    reg["HuberRegressor"] = {
        "estimator": HuberRegressor(max_iter=500),
        "param_grid": {
            "poly__degree": [1, 2],
            "regressor__epsilon": [1.1, 1.35, 1.5, 2.0],
            "regressor__alpha": [0.0, 0.0001, 0.001],
        },
        "param_dist": {
            "poly__degree": [1, 2],
            "regressor__epsilon": np.linspace(1.1, 2.5, 15),
            "regressor__alpha": np.logspace(-5, -1, 20),
        },
    }
    reg["SGDRegressor"] = {
        "estimator": SGDRegressor(max_iter=1000, tol=1e-3),
        "param_grid": {
            "poly__degree": [1, 2],
            "regressor__penalty": ["l2", "l1", "elasticnet"],
            "regressor__alpha": [0.0001, 0.001, 0.01],
            "regressor__learning_rate": ["optimal", "invscaling", "adaptive"],
        },
        "param_dist": {
            "poly__degree": [1, 2],
            "regressor__penalty": ["l2", "l1", "elasticnet"],
            "regressor__alpha": np.logspace(-5, -1, 30),
            "regressor__learning_rate": ["optimal", "invscaling", "adaptive"],
        },
    }
    reg["TheilSenRegressor"] = {
        "estimator": TheilSenRegressor(max_iter=200),
        "param_grid": {"poly__degree": [1, 2]},
        "param_dist": {"poly__degree": [1, 2]},
    }

    # ---- Kernel Ridge ---------------------------------------------------- #
    reg["KernelRidge"] = {
        "estimator": KernelRidge(),
        "param_grid": {
            "regressor__alpha": [0.001, 0.01, 0.1, 1.0],
            "regressor__kernel": ["rbf", "polynomial", "laplacian"],
            "regressor__gamma": [0.01, 0.1, 1.0, 10.0],
        },
        "param_dist": {
            "regressor__alpha": np.logspace(-3, 2, 30),
            "regressor__kernel": ["rbf", "polynomial", "laplacian"],
            "regressor__gamma": np.logspace(-3, 2, 30),
        },
    }

    # ---- SVR ------------------------------------------------------------- #
    reg["SVR"] = {
        "estimator": SVR(),
        "param_grid": {
            "regressor__kernel": ["rbf", "poly", "linear"],
            "regressor__C": [0.1, 1.0, 10.0, 100.0],
            "regressor__epsilon": [0.01, 0.1, 0.5],
            "regressor__gamma": ["scale", "auto"],
        },
        "param_dist": {
            "regressor__kernel": ["rbf", "poly", "linear"],
            "regressor__C": np.logspace(-1, 3, 30),
            "regressor__epsilon": np.logspace(-2, 0, 20),
            "regressor__gamma": ["scale", "auto"],
        },
    }

    # ---- KNN ------------------------------------------------------------- #
    reg["KNeighborsRegressor"] = {
        "estimator": KNeighborsRegressor(),
        "param_grid": {
            "regressor__n_neighbors": [3, 5, 7, 11, 15],
            "regressor__weights": ["uniform", "distance"],
            "regressor__p": [1, 2],
        },
        "param_dist": {
            "regressor__n_neighbors": list(range(2, 20)),
            "regressor__weights": ["uniform", "distance"],
            "regressor__p": [1, 2],
        },
    }

    # ---- Trees ----------------------------------------------------------- #
    reg["DecisionTreeRegressor"] = {
        "estimator": DecisionTreeRegressor(),
        "param_grid": {
            "regressor__max_depth": [None, 3, 5, 10, 20],
            "regressor__min_samples_split": [2, 5, 10],
            "regressor__min_samples_leaf": [1, 2, 5],
        },
        "param_dist": {
            "regressor__max_depth": [None, 3, 5, 7, 10, 15, 20],
            "regressor__min_samples_split": list(range(2, 20)),
            "regressor__min_samples_leaf": list(range(1, 10)),
        },
    }
    reg["ExtraTreeRegressor"] = {
        "estimator": ExtraTreeRegressor(),
        "param_grid": {
            "regressor__max_depth": [None, 5, 10, 20],
            "regressor__min_samples_split": [2, 5, 10],
        },
        "param_dist": {
            "regressor__max_depth": [None, 3, 5, 10, 20],
            "regressor__min_samples_split": list(range(2, 15)),
        },
    }

    # ---- Ensembles ------------------------------------------------------- #
    reg["RandomForestRegressor"] = {
        "estimator": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "param_grid": {
            "regressor__n_estimators": [50, 100, 200],
            "regressor__max_depth": [None, 5, 10],
            "regressor__min_samples_split": [2, 5],
        },
        "param_dist": {
            "regressor__n_estimators": [50, 100, 150, 200],
            "regressor__max_depth": [None, 5, 10, 20],
            "regressor__min_samples_split": list(range(2, 15)),
            "regressor__max_features": ["sqrt", "log2", None],
        },
    }
    reg["ExtraTreesRegressor"] = {
        "estimator": ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "param_grid": {
            "regressor__n_estimators": [50, 100, 200],
            "regressor__max_depth": [None, 5, 10],
        },
        "param_dist": {
            "regressor__n_estimators": [50, 100, 150, 200],
            "regressor__max_depth": [None, 5, 10, 20],
            "regressor__min_samples_split": list(range(2, 15)),
        },
    }
    reg["GradientBoostingRegressor"] = {
        "estimator": GradientBoostingRegressor(random_state=42),
        "param_grid": {
            "regressor__n_estimators": [100, 200],
            "regressor__learning_rate": [0.05, 0.1, 0.2],
            "regressor__max_depth": [3, 5, 7],
            "regressor__subsample": [0.8, 1.0],
        },
        "param_dist": {
            "regressor__n_estimators": [50, 100, 200, 300],
            "regressor__learning_rate": np.logspace(-2, 0, 20),
            "regressor__max_depth": [2, 3, 4, 5, 6, 7],
            "regressor__subsample": np.linspace(0.5, 1.0, 10),
        },
    }
    reg["HistGradientBoostingRegressor"] = {
        "estimator": HistGradientBoostingRegressor(random_state=42),
        "param_grid": {
            "regressor__max_iter": [100, 200],
            "regressor__learning_rate": [0.05, 0.1, 0.2],
            "regressor__max_depth": [None, 5, 10],
            "regressor__l2_regularization": [0.0, 0.1, 1.0],
        },
        "param_dist": {
            "regressor__max_iter": [50, 100, 200, 300],
            "regressor__learning_rate": np.logspace(-2, 0, 20),
            "regressor__max_depth": [None, 3, 5, 7, 10],
            "regressor__l2_regularization": np.logspace(-3, 1, 20),
        },
    }
    reg["AdaBoostRegressor"] = {
        "estimator": AdaBoostRegressor(random_state=42),
        "param_grid": {
            "regressor__n_estimators": [50, 100, 200],
            "regressor__learning_rate": [0.5, 1.0, 2.0],
            "regressor__loss": ["linear", "square", "exponential"],
        },
        "param_dist": {
            "regressor__n_estimators": [50, 100, 150, 200],
            "regressor__learning_rate": np.logspace(-1, 1, 20),
            "regressor__loss": ["linear", "square", "exponential"],
        },
    }
    reg["BaggingRegressor"] = {
        "estimator": BaggingRegressor(random_state=42, n_jobs=-1),
        "param_grid": {
            "regressor__n_estimators": [10, 20, 50],
            "regressor__max_samples": [0.5, 0.75, 1.0],
            "regressor__max_features": [0.5, 0.75, 1.0],
        },
        "param_dist": {
            "regressor__n_estimators": [10, 20, 50, 100],
            "regressor__max_samples": np.linspace(0.5, 1.0, 10),
            "regressor__max_features": np.linspace(0.5, 1.0, 10),
        },
    }

    # ---- Gaussian Process ------------------------------------------------ #
    gp_kernels = [
        1.0 * RBF(length_scale=1.0),
        1.0 * Matern(length_scale=1.0, nu=1.5),
        1.0 * RationalQuadratic(length_scale=1.0, alpha=1.0),
        1.0 * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
    ]
    reg["GaussianProcessRegressor"] = {
        "estimator": GaussianProcessRegressor(random_state=42, normalize_y=True),
        "param_grid": {"regressor__kernel": gp_kernels[:2], "regressor__alpha": [1e-10, 1e-5, 1e-2]},
        "param_dist": {"regressor__kernel": gp_kernels, "regressor__alpha": np.logspace(-10, -1, 20)},
    }

    # ---- MLP ------------------------------------------------------------- #
    reg["MLPRegressor"] = {
        "estimator": MLPRegressor(max_iter=1000, random_state=42),
        "param_grid": {
            "regressor__hidden_layer_sizes": [(64,), (128,), (64, 64), (128, 64)],
            "regressor__activation": ["relu", "tanh"],
            "regressor__alpha": [0.0001, 0.001, 0.01],
            "regressor__learning_rate_init": [0.001, 0.01],
        },
        "param_dist": {
            "regressor__hidden_layer_sizes": [
                (32,), (64,), (128,), (256,),
                (64, 32), (128, 64), (128, 64, 32), (256, 128, 64),
            ],
            "regressor__activation": ["relu", "tanh", "logistic"],
            "regressor__alpha": np.logspace(-5, -1, 30),
            "regressor__learning_rate_init": np.logspace(-4, -1, 20),
        },
    }

    # ---- PLS ------------------------------------------------------------- #
    reg["PLSRegression"] = {
        "estimator": PLSRegression(),
        "param_grid": {"regressor__n_components": [1, 2]},
        "param_dist": {"regressor__n_components": [1, 2]},
    }

    return reg


REGRESSOR_REGISTRY = build_regressor_registry()

# ---------------------------------------------------------------------------
# Pipeline builder
# ---------------------------------------------------------------------------
def build_pipeline(regressor_name: str) -> Pipeline:
    entry = REGRESSOR_REGISTRY[regressor_name]
    return Pipeline([
        ("scaler", StandardScaler()),
        ("poly",   PolynomialFeatures(degree=2, include_bias=False)),
        ("regressor", entry["estimator"]),
    ])


# ---------------------------------------------------------------------------
# Tune one target column for one component
# ---------------------------------------------------------------------------
def tune_target(
    X: np.ndarray,
    y: np.ndarray,
    component: str,
    target: str,
    search_type: str,
    cv_folds: int,
    n_iter: int,
    n_jobs: int,
    selected_regressors: list[str] | None,
) -> list[dict]:
    """
    Run hyperparameter search over all (or selected) regressors.
    Returns a list of result dicts sorted by CV R².
    """
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    regressor_names = selected_regressors or list(REGRESSOR_REGISTRY.keys())
    results = []

    for reg_name in regressor_names:
        if reg_name not in REGRESSOR_REGISTRY:
            logger.warning("Unknown regressor: %s – skipping", reg_name)
            continue

        logger.info("    [%s] %s", target, reg_name)
        entry   = REGRESSOR_REGISTRY[reg_name]
        pipeline = build_pipeline(reg_name)

        t0 = time.time()
        try:
            # Add poly__degree to param grid only for regressors whose grid
            # already includes it; otherwise default degree=2 stays fixed.
            if search_type == "grid":
                param_space = entry["param_grid"]
                searcher = GridSearchCV(
                    pipeline, param_space,
                    scoring="r2", cv=cv, n_jobs=n_jobs, refit=True,
                    error_score="raise",
                )
            else:  # random
                param_space = entry["param_dist"]
                searcher = RandomizedSearchCV(
                    pipeline, param_space,
                    n_iter=min(n_iter, _count_combinations(param_space)),
                    scoring="r2", cv=cv, n_jobs=n_jobs, refit=True,
                    random_state=42, error_score="raise",
                )
            searcher.fit(X, y)
            best_pipeline = searcher.best_estimator_
            best_params   = searcher.best_params_
            cv_r2         = searcher.best_score_

        except Exception as exc:
            logger.warning("    %s FAILED: %s", reg_name, exc)
            continue

        # Recompute full-dataset metrics with best pipeline
        y_pred = best_pipeline.predict(X)
        r2  = r2_score(y, y_pred)
        mse = mean_squared_error(y, y_pred)
        mae = mean_absolute_error(y, y_pred)
        elapsed = time.time() - t0

        results.append({
            "component":   component,
            "target":      target,
            "regressor":   reg_name,
            "cv_r2":       round(cv_r2, 6),
            "train_r2":    round(r2, 6),
            "train_mse":   round(mse, 6),
            "train_mae":   round(mae, 6),
            "best_params": json.dumps(best_params),
            "elapsed_s":   round(elapsed, 2),
            "_pipeline":   best_pipeline,  # kept in memory, not saved to CSV
        })
        logger.info(
            "      → cv_R²=%.4f  train_R²=%.4f  MSE=%.4f  (%.1fs)",
            cv_r2, r2, mse, elapsed,
        )

    results.sort(key=lambda d: d["cv_r2"], reverse=True)
    return results


def _count_combinations(param_dist: dict) -> int:
    """Rough upper bound on distinct combinations (for capping n_iter)."""
    total = 1
    for v in param_dist.values():
        if hasattr(v, "__len__"):
            total *= len(v)
        else:
            total *= 50  # scipy dist – treat as large
    return max(total, 1)


# ---------------------------------------------------------------------------
# Save best model
# ---------------------------------------------------------------------------
def save_best_model(result: dict, component: str, target: str):
    comp_dir = MODELS_DIR / component
    comp_dir.mkdir(parents=True, exist_ok=True)
    fname = comp_dir / f"{target}__best_{result['regressor']}.pkl"
    pipeline = result.pop("_pipeline")
    with open(fname, "wb") as fh:
        pickle.dump({"pipeline": pipeline, "metadata": result}, fh)
    result["_pipeline"] = pipeline  # restore in-memory reference
    result["model_file"] = str(fname)
    logger.info("      Saved model → %s", fname.name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Operation 2 – Hyperparameter Tuning")
    parser.add_argument("--component", default=None,
                        help="Component name (default: first found in MergedData)")
    parser.add_argument("--targets", nargs="+", default=None,
                        help="Target columns to model (default: all 8 S-param cols)")
    parser.add_argument("--regressors", nargs="+", default=None,
                        help="Regressor names to include (default: all)")
    parser.add_argument("--search", choices=["grid", "random"], default="random",
                        help="Search strategy (default: random)")
    parser.add_argument("--cv", type=int, default=5, help="CV folds (default: 5)")
    parser.add_argument("--n_iter", "--n-iter", dest="n_iter", type=int, default=30,
                        help="Iterations for RandomizedSearchCV (default: 30)")
    parser.add_argument("--n_jobs", "--n-jobs", dest="n_jobs", type=int, default=-1,
                        help="Parallel jobs (default: -1 = all cores)")
    return parser.parse_args()


def run(component=None, targets=None, regressors=None,
        search="random", cv=5, n_iter=30, n_jobs=-1):

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load composite dataset -----------------------------------------
    comp_file = MERGED_DIR / "composite_dataset.csv"
    if not comp_file.exists():
        logger.error("Composite dataset not found: %s\nRun op1_merge_datasets.py first.", comp_file)
        sys.exit(1)

    df = pd.read_csv(comp_file)
    df = df.dropna(subset=["temperature_C"])

    # --- Select component -------------------------------------------------
    available = df["component"].unique().tolist()
    if component is None:
        component = available[0]
        logger.info("No component specified. Using: %s", component)
    elif component not in available:
        logger.error("Component '%s' not found. Available: %s", component, available)
        sys.exit(1)

    df_comp = df[df["component"] == component].copy()
    logger.info("Component: %s  |  rows: %d", component, len(df_comp))

    # --- Feature matrix ---------------------------------------------------
    X = df_comp[FEATURE_COLS].values
    target_cols = targets or ALL_TARGET_COLS

    # --- Tune per target --------------------------------------------------
    all_results = []
    for target in target_cols:
        if target not in df_comp.columns:
            logger.warning("Target column '%s' not found – skipping.", target)
            continue
        y = df_comp[target].values
        logger.info("=" * 60)
        logger.info("Tuning target: %s", target)
        logger.info("=" * 60)
        results = tune_target(
            X, y, component, target,
            search_type=search,
            cv_folds=cv,
            n_iter=n_iter,
            n_jobs=n_jobs,
            selected_regressors=regressors,
        )
        if not results:
            continue
        # Save best model
        best = results[0]
        save_best_model(best, component, target)
        all_results.extend(results)

    # --- Persist results table -------------------------------------------
    df_results = pd.DataFrame([
        {k: v for k, v in r.items() if k != "_pipeline"} for r in all_results
    ])
    df_results.to_csv(RESULTS_FILE, index=False)
    logger.info("Tuning results saved → %s", RESULTS_FILE)

    # Print leaderboard
    print("\n" + "=" * 80)
    print("TUNING LEADERBOARD (top per target, sorted by CV R²)")
    print("=" * 80)
    top = (
        df_results.sort_values("cv_r2", ascending=False)
        .groupby("target")
        .first()
        .reset_index()[["component", "target", "regressor", "cv_r2", "train_r2", "train_mse"]]
    )
    print(top.to_string(index=False))

    return all_results


if __name__ == "__main__":
    args = parse_args()
    run(
        component=args.component,
        targets=args.targets,
        regressors=args.regressors,
        search=args.search,
        cv=args.cv,
        n_iter=args.n_iter,
        n_jobs=args.n_jobs,
    )
