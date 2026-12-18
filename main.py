"""
main.py – ADI RF Data Modeling Orchestrator
============================================
Runs all four operations in sequence (or individually):

  Op 1 → Merge S-param dataset files        → MergedData/
  Op 2 → Hyperparameter tuning              → Models/
  Op 3 → Plots & interactive queries        → Plots/
  Op 4 → Continuous-time Laplace TF fitting → Models/<comp>/laplace_tf/ & Plots/

Usage examples:
  # Run full pipeline (all 4 ops) for ADPA9005AEHZ:
  python main.py

  # Run only Laplace transfer function fitting (Op 4):
  python main.py --ops 4 --laplace-temp 25.0 --num-order 4 --den-order 5

  # Tune only selected targets with random search:
  python main.py --ops 2 3 --targets S21_Mag_dB S21_Phase_deg --search random --n-iter 40

  # Query a specific point after tuning:
  python main.py --ops 3 --query-freq 10.0 --query-temp 50.0

  # List all available regressor names:
  python main.py --list-regressors
"""

import argparse
import sys
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="ADI RF S-Parameter Data Modeling Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--ops", nargs="+", type=int, choices=[1, 2, 3, 4], default=[1, 2, 3, 4],
        help="Which operations to run (default: 1 2 3 4)",
    )
    parser.add_argument("--component", default=None,
                        help="Component folder name (default: auto-detect first found)")
    parser.add_argument(
        "--targets", nargs="+", default=None,
        help="S-parameter target columns to model. Available:\n"
             "  S11_Mag_dB  S11_Phase_deg  S21_Mag_dB  S21_Phase_deg\n"
             "  S12_Mag_dB  S12_Phase_deg  S22_Mag_dB  S22_Phase_deg\n"
             "(default: all 8)",
    )
    parser.add_argument(
        "--regressors", nargs="+", default=None,
        help="Regressor names to use in tuning (default: all). "
             "Use --list-regressors to see names.",
    )
    parser.add_argument(
        "--search", choices=["grid", "random"], default="random",
        help="Hyperparameter search strategy (default: random)",
    )
    parser.add_argument(
        "--cv", type=int, default=5, help="Cross-validation folds (default: 5)",
    )
    parser.add_argument(
        "--n-iter", type=int, default=30,
        help="Iterations for RandomizedSearchCV (default: 30)",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=-1,
        help="Parallel jobs (default: -1 = all CPU cores)",
    )
    parser.add_argument(
        "--query-freq", type=float, default=None,
        help="Frequency (GHz) for query demo in Op 3",
    )
    parser.add_argument(
        "--query-temp", type=float, default=None,
        help="Temperature (°C) for query demo in Op 3",
    )
    parser.add_argument(
        "--laplace-temp", type=float, default=25.0,
        help="Operating temperature (°C) for Laplace TF fitting in Op 4 (default: 25.0)",
    )
    parser.add_argument(
        "--num-order", type=int, default=4,
        help="Numerator polynomial order m for Laplace TF fitting in Op 4 (default: 4)",
    )
    parser.add_argument(
        "--den-order", type=int, default=5,
        help="Denominator polynomial order n for Laplace TF fitting in Op 4 (default: 5)",
    )
    parser.add_argument(
        "--list-regressors", action="store_true",
        help="Print all available regressor names and exit",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_regressors:
        from op2_hyperparameter_tuning import REGRESSOR_REGISTRY
        print("\nAvailable regressors for --regressors flag:")
        print("-" * 50)
        for name in sorted(REGRESSOR_REGISTRY.keys()):
            print(f"  {name}")
        print("-" * 50)
        sys.exit(0)

    logger.info("=" * 70)
    logger.info("ADI RF S-Parameter Data Modeling Pipeline")
    logger.info("=" * 70)
    logger.info("Operations to run : %s", args.ops)
    logger.info("Component         : %s", args.component or "auto")
    logger.info("Targets           : %s", args.targets or "all")
    logger.info("Search strategy   : %s", args.search)
    logger.info("CV folds          : %d", args.cv)
    logger.info("n_iter (random)   : %d", args.n_iter)
    logger.info("n_jobs            : %d", args.n_jobs)
    logger.info("=" * 70)

    # --- Operation 1: Merge ----------------------------------------------
    if 1 in args.ops:
        logger.info("\n>>> OPERATION 1: Merging datasets ...")
        import op1_merge_datasets
        op1_merge_datasets.run()

    # --- Operation 2: Hyperparameter tuning ------------------------------
    if 2 in args.ops:
        logger.info("\n>>> OPERATION 2: Hyperparameter tuning ...")
        import op2_hyperparameter_tuning
        op2_hyperparameter_tuning.run(
            component=args.component,
            targets=args.targets,
            regressors=args.regressors,
            search=args.search,
            cv=args.cv,
            n_iter=args.n_iter,
            n_jobs=args.n_jobs,
        )

    # --- Operation 3: Plots & Query --------------------------------------
    if 3 in args.ops:
        logger.info("\n>>> OPERATION 3: Generating plots and running query demo ...")
        import op3_plots_and_query
        op3_plots_and_query.run(
            component=args.component,
            targets=args.targets,
            query_freq=args.query_freq,
            query_temp=args.query_temp,
        )

    # --- Operation 4: Laplace Transfer Function Fitting ------------------
    if 4 in args.ops:
        logger.info("\n>>> OPERATION 4: Continuous-Time Laplace Transfer Function Fitting ...")
        import op4_laplace_transfer_function
        op4_laplace_transfer_function.run_operation_4(
            component=args.component or "ADPA9005AEHZ",
            temperature_c=args.laplace_temp,
            num_order=args.num_order,
            den_order=args.den_order,
        )

    logger.info("=" * 70)
    logger.info("Pipeline complete.")
    logger.info("  Merged data  → MergedData/")
    logger.info("  ML Models    → Models/")
    logger.info("  Laplace TFs  → Models/<comp>/laplace_tf/")
    logger.info("  Plots        → Plots/")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

