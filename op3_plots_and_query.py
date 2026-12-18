"""
Operation 3: Comparison Plots – Measured vs Model Predictions
=============================================================
Loads the best-tuned pipeline models from the 'Models/' directory and
generates a rich set of comparison plots:

  1. Measured vs Predicted overlays (Magnitude & Phase) across temperature
  2. Residuals (error) plots per target
  3. Scatter: Actual vs Predicted with identity line
  4. Temperature interpolation/extrapolation demo curves
  5. 2-D heat-map surface: target value vs (Frequency, Temperature)
  6. Model leaderboard bar chart (CV R²)

All plots are saved to 'Plots/<component>/' directory as high-resolution PNGs.
Interactive query function lets you get Sxy_Mag / Sxy_Phase at any
(Frequency_GHz, Temperature_C) using the best loaded model.

Usage:
    python op3_plots_and_query.py [--component ADPA9005AEHZ]
                                  [--targets S21_Mag_dB S21_Phase_deg ...]
                                  [--query-freq 5.0]
                                  [--query-temp 50.0]
"""

# ---------------------------------------------------------------------------
# Standard Library
# ---------------------------------------------------------------------------
import argparse
import logging
import pickle
import sys
import warnings
from pathlib import Path

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – safe for all envs
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import AutoMinorLocator
from scipy.interpolate import griddata

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = Path(__file__).resolve().parent
MERGED_DIR = BASE_DIR / "MergedData"
MODELS_DIR = BASE_DIR / "Models"
PLOTS_DIR  = BASE_DIR / "Plots"

FEATURE_COLS = ["Frequency_GHz", "temperature_C"]
ALL_TARGET_COLS = [
    "S11_Mag_dB", "S11_Phase_deg",
    "S21_Mag_dB", "S21_Phase_deg",
    "S12_Mag_dB", "S12_Phase_deg",
    "S22_Mag_dB", "S22_Phase_deg",
]

# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------
TEMP_COLORS = {
    -40: "#2196F3",   # blue
    25:  "#4CAF50",   # green
    85:  "#F44336",   # red
}

def _style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "legend.framealpha": 0.85,
        "legend.fontsize": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

_style()

# ---------------------------------------------------------------------------
# Load best model for a target
# ---------------------------------------------------------------------------
def load_best_model(component: str, target: str):
    """
    Scan Models/<component>/ for pkl files matching the target and load them.
    Returns list of (regressor_name, pipeline, metadata) sorted by cv_r2.
    """
    model_dir = MODELS_DIR / component
    if not model_dir.exists():
        logger.error("Model directory not found: %s", model_dir)
        return []

    models = []
    for pkl_file in model_dir.glob(f"{target}__best_*.pkl"):
        with open(pkl_file, "rb") as fh:
            obj = pickle.load(fh)
        reg_name = pkl_file.stem.split("__best_", 1)[1]
        models.append((reg_name, obj["pipeline"], obj["metadata"]))

    # Sort by cv_r2 descending
    models.sort(key=lambda t: t[2].get("cv_r2", -999), reverse=True)
    return models


# ---------------------------------------------------------------------------
# QUERY FUNCTION – the main public API
# ---------------------------------------------------------------------------
def query_model(
    component: str,
    target: str,
    frequency_ghz: float,
    temperature_c: float,
) -> dict:
    """
    Query the best trained model for a component/target at given
    (frequency_GHz, temperature_C).  Performs interpolation / extrapolation
    automatically through the trained sklearn pipeline.

    Returns:
        {
          "component":    str,
          "target":       str,
          "frequency_ghz": float,
          "temperature_c": float,
          "predicted_value": float,
          "regressor":    str,
          "cv_r2":        float,
          "unit":         str,
        }
    """
    models = load_best_model(component, target)
    if not models:
        raise FileNotFoundError(
            f"No model found for component='{component}', target='{target}'. "
            f"Run op2_hyperparameter_tuning.py first."
        )
    reg_name, pipeline, meta = models[0]
    X_query = np.array([[frequency_ghz, temperature_c]])
    pred = pipeline.predict(X_query)[0]
    unit = "dB" if "Mag" in target else "deg"
    result = {
        "component":       component,
        "target":          target,
        "frequency_ghz":   frequency_ghz,
        "temperature_c":   temperature_c,
        "predicted_value": round(pred, 6),
        "regressor":       reg_name,
        "cv_r2":           meta.get("cv_r2", None),
        "unit":            unit,
    }
    return result


def batch_query(
    component: str,
    queries: list[dict],  # each dict: {"target": ..., "frequency_ghz": ..., "temperature_c": ...}
) -> pd.DataFrame:
    """
    Batch version of query_model. Returns a DataFrame with one row per query.
    """
    rows = []
    for q in queries:
        try:
            r = query_model(component, q["target"], q["frequency_ghz"], q["temperature_c"])
            rows.append(r)
        except Exception as exc:
            logger.warning("Query failed: %s", exc)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plot 1: Measured vs Predicted overlaid per temperature sweep
# ---------------------------------------------------------------------------
def plot_measured_vs_predicted(df_comp, component, target, pipeline, out_dir):
    temps = sorted(df_comp["temperature_C"].unique())
    ncols = 2
    nrows = (len(temps) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows), constrained_layout=True)
    axes = np.array(axes).flatten()

    for idx, temp in enumerate(temps):
        ax = axes[idx]
        mask = df_comp["temperature_C"] == temp
        sub  = df_comp[mask].sort_values("Frequency_GHz")
        freq = sub["Frequency_GHz"].values
        y_meas = sub[target].values

        # Dense prediction curve for smooth overlay
        freq_dense = np.linspace(freq.min(), freq.max(), 500)
        X_dense = np.column_stack([freq_dense, np.full(500, temp)])
        y_pred_dense = pipeline.predict(X_dense)

        col = TEMP_COLORS.get(temp, "#9C27B0")
        ax.plot(freq, y_meas, "o", markersize=3, color=col, label="Measured", alpha=0.8)
        ax.plot(freq_dense, y_pred_dense, "-", lw=2, color=col, label="Model", alpha=0.9)
        ax.set_title(f"T = {temp} °C")
        ax.set_xlabel("Frequency (GHz)")
        unit = "dB" if "Mag" in target else "deg"
        ax.set_ylabel(f"{target} ({unit})")
        ax.legend()
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())

    # Hide unused subplots
    for idx in range(len(temps), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(f"{component}  –  {target}\nMeasured vs Model Prediction", fontsize=12, fontweight="bold")
    fname = out_dir / f"{target}__measured_vs_predicted.png"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Saved: %s", fname.name)
    return fname


# ---------------------------------------------------------------------------
# Plot 2: All temperatures overlaid on one axes (Measured + Predicted)
# ---------------------------------------------------------------------------
def plot_all_temps_overlay(df_comp, component, target, pipeline, out_dir):
    fig, (ax_mag, ax_res) = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True,
                                          gridspec_kw={"height_ratios": [3, 1]})
    unit = "dB" if "Mag" in target else "deg"
    temps = sorted(df_comp["temperature_C"].unique())

    for temp in temps:
        mask = df_comp["temperature_C"] == temp
        sub  = df_comp[mask].sort_values("Frequency_GHz")
        freq = sub["Frequency_GHz"].values
        y_meas = sub[target].values

        freq_dense = np.linspace(freq.min(), freq.max(), 500)
        X_dense = np.column_stack([freq_dense, np.full(500, temp)])
        y_pred_dense = pipeline.predict(X_dense)

        # Residuals at measurement points
        X_meas = np.column_stack([freq, np.full(len(freq), temp)])
        y_pred_meas = pipeline.predict(X_meas)
        residuals = y_meas - y_pred_meas

        col = TEMP_COLORS.get(temp, "#9C27B0")
        ax_mag.plot(freq, y_meas, "o", markersize=3, color=col, alpha=0.6, label=f"{temp}°C Meas")
        ax_mag.plot(freq_dense, y_pred_dense, "-", lw=2.0, color=col, alpha=0.9, label=f"{temp}°C Model")
        ax_res.plot(freq, residuals, ".", markersize=3, color=col, alpha=0.7, label=f"{temp}°C")

    ax_mag.set_title(f"{component}  –  {target}\nAll Temperatures: Measured vs Model", fontsize=11, fontweight="bold")
    ax_mag.set_xlabel("Frequency (GHz)")
    ax_mag.set_ylabel(f"{target} ({unit})")
    ax_mag.legend(ncol=2)

    ax_res.axhline(0, color="black", lw=0.8, ls="--")
    ax_res.set_title("Residuals (Measured − Predicted)")
    ax_res.set_xlabel("Frequency (GHz)")
    ax_res.set_ylabel(f"Residual ({unit})")
    ax_res.legend()

    fname = out_dir / f"{target}__overlay_all_temps.png"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Saved: %s", fname.name)
    return fname


# ---------------------------------------------------------------------------
# Plot 3: Actual vs Predicted scatter
# ---------------------------------------------------------------------------
def plot_actual_vs_predicted_scatter(df_comp, component, target, pipeline, out_dir):
    X = df_comp[FEATURE_COLS].values
    y_true = df_comp[target].values
    y_pred = pipeline.predict(X)
    temps  = df_comp["temperature_C"].values

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    unique_temps = sorted(np.unique(temps))
    for temp in unique_temps:
        mask = temps == temp
        col  = TEMP_COLORS.get(temp, "#9C27B0")
        ax.scatter(y_true[mask], y_pred[mask], s=12, color=col, alpha=0.6, label=f"{temp}°C")

    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "k--", lw=1.5, label="Ideal (y=x)")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    unit = "dB" if "Mag" in target else "deg"
    ax.set_title(f"{component}  –  {target}\nActual vs Predicted ({unit})", fontweight="bold")
    ax.legend()
    fname = out_dir / f"{target}__scatter_actual_vs_predicted.png"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Saved: %s", fname.name)
    return fname


# ---------------------------------------------------------------------------
# Plot 4: Temperature interpolation / extrapolation demo
# ---------------------------------------------------------------------------
def plot_interp_extrap_demo(df_comp, component, target, pipeline, out_dir):
    """
    Show model prediction at temperatures beyond measured range (extrapolation)
    and between measured temperatures (interpolation).
    """
    meas_temps = sorted(df_comp["temperature_C"].unique())
    t_min, t_max = min(meas_temps), max(meas_temps)
    # Interpolation points
    interp_temps = np.linspace(t_min, t_max, 7)
    # Extrapolation tails ±20 °C beyond measured range
    extrap_temps = np.array([t_min - 20, t_min - 10] + list(interp_temps) + [t_max + 10, t_max + 20])

    freq_range = df_comp["Frequency_GHz"]
    freq_dense = np.linspace(freq_range.min(), freq_range.max(), 400)

    cmap = matplotlib.colormaps["plasma"].resampled(len(extrap_temps))
    fig, ax = plt.subplots(figsize=(13, 6), constrained_layout=True)

    for i, temp in enumerate(extrap_temps):
        X_q = np.column_stack([freq_dense, np.full(400, temp)])
        y_pred = pipeline.predict(X_q)
        ls  = "--" if temp < t_min or temp > t_max else "-"
        lbl = f"{temp:.0f}°C {'(extrap)' if (temp < t_min or temp > t_max) else ''}"
        ax.plot(freq_dense, y_pred, ls=ls, lw=1.5, color=cmap(i), label=lbl)

    # Overlay raw measurements
    for temp in meas_temps:
        sub = df_comp[df_comp["temperature_C"] == temp].sort_values("Frequency_GHz")
        ax.plot(sub["Frequency_GHz"], sub[target], "o", markersize=4,
                color=TEMP_COLORS.get(temp, "gray"), alpha=0.6)

    unit = "dB" if "Mag" in target else "deg"
    ax.set_title(
        f"{component}  –  {target}\nInterpolation (—) & Extrapolation (--) across Temperature",
        fontweight="bold",
    )
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel(f"{target} ({unit})")
    ax.legend(ncol=3, fontsize=7)

    fname = out_dir / f"{target}__interp_extrap_demo.png"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Saved: %s", fname.name)
    return fname


# ---------------------------------------------------------------------------
# Plot 5: 2-D Heatmap Surface (Freq × Temp)
# ---------------------------------------------------------------------------
def plot_2d_heatmap(df_comp, component, target, pipeline, out_dir):
    freq_arr = np.linspace(df_comp["Frequency_GHz"].min(), df_comp["Frequency_GHz"].max(), 300)
    t_min = df_comp["temperature_C"].min() - 10
    t_max = df_comp["temperature_C"].max() + 10
    temp_arr = np.linspace(t_min, t_max, 200)

    FF, TT = np.meshgrid(freq_arr, temp_arr)
    X_grid = np.column_stack([FF.ravel(), TT.ravel()])
    Z = pipeline.predict(X_grid).reshape(FF.shape)

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    pcm = ax.pcolormesh(FF, TT, Z, cmap="RdYlBu_r", shading="auto")
    cb  = fig.colorbar(pcm, ax=ax, pad=0.01)
    unit = "dB" if "Mag" in target else "deg"
    cb.set_label(f"{target} ({unit})")

    # Overlay measured points
    ax.scatter(
        df_comp["Frequency_GHz"], df_comp["temperature_C"],
        s=6, c="white", alpha=0.4, label="Measured points",
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(
        f"{component}  –  {target}\n2-D Surface: Freq × Temp (white dots = measured)",
        fontweight="bold",
    )
    fname = out_dir / f"{target}__2d_heatmap.png"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Saved: %s", fname.name)
    return fname


# ---------------------------------------------------------------------------
# Plot 6: Leaderboard – CV R² bar chart across regressors
# ---------------------------------------------------------------------------
def plot_leaderboard(component, out_dir):
    results_file = MODELS_DIR / "tuning_results.csv"
    if not results_file.exists():
        logger.warning("tuning_results.csv not found – skipping leaderboard plot.")
        return

    df_res = pd.read_csv(results_file)
    df_res = df_res[df_res["component"] == component]
    if df_res.empty:
        return

    targets = df_res["target"].unique()
    fig, axes = plt.subplots(
        len(targets), 1,
        figsize=(12, 3 * len(targets)),
        constrained_layout=True,
    )
    if len(targets) == 1:
        axes = [axes]

    for ax, target in zip(axes, targets):
        sub = df_res[df_res["target"] == target].sort_values("cv_r2", ascending=True)
        colors = [
            "#F44336" if v < 0.5 else "#FF9800" if v < 0.8 else "#4CAF50"
            for v in sub["cv_r2"]
        ]
        bars = ax.barh(sub["regressor"], sub["cv_r2"], color=colors, edgecolor="white", height=0.7)
        ax.axvline(x=0.95, color="navy", lw=1.0, ls="--", alpha=0.7, label="R²=0.95")
        ax.set_xlim(min(sub["cv_r2"].min() - 0.05, -0.1), 1.05)
        ax.set_title(f"{target}  –  Regressor CV R²", fontweight="bold")
        ax.set_xlabel("Cross-Validated R²")
        ax.legend(loc="lower right", fontsize=7)
        # Annotate bars
        for bar, val in zip(bars, sub["cv_r2"]):
            ax.text(
                bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=7,
            )

    fig.suptitle(f"{component}  –  Regressor Leaderboard", fontsize=12, fontweight="bold")
    fname = out_dir / "regressor_leaderboard.png"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Saved: %s", fname.name)
    return fname


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Operation 3 – Plots & Query")
    parser.add_argument("--component", default=None)
    parser.add_argument("--targets", nargs="+", default=None)
    parser.add_argument("--query-freq", "--query_freq", dest="query_freq", type=float, default=None,
                        help="Frequency (GHz) for a quick query demo")
    parser.add_argument("--query-temp", "--query_temp", dest="query_temp", type=float, default=None,
                        help="Temperature (°C) for a quick query demo")
    return parser.parse_args()


def run(component=None, targets=None, query_freq=None, query_temp=None):
    # --- Load data -------------------------------------------------------
    comp_file = MERGED_DIR / "composite_dataset.csv"
    if not comp_file.exists():
        logger.error("composite_dataset.csv not found. Run op1_merge_datasets.py first.")
        sys.exit(1)

    df = pd.read_csv(comp_file)
    df = df.dropna(subset=["temperature_C"])

    available_comps = df["component"].unique().tolist()
    if component is None:
        component = available_comps[0]
        logger.info("No component specified. Using: %s", component)

    df_comp = df[df["component"] == component].copy()

    out_dir = PLOTS_DIR / component
    out_dir.mkdir(parents=True, exist_ok=True)

    target_cols = targets or ALL_TARGET_COLS

    # --- Generate per-target plots ----------------------------------------
    for target in target_cols:
        if target not in df_comp.columns:
            logger.warning("Target '%s' not in dataset – skipping.", target)
            continue

        models = load_best_model(component, target)
        if not models:
            logger.warning("No model found for target '%s'. Run op2 first.", target)
            continue

        reg_name, pipeline, meta = models[0]
        logger.info("=" * 60)
        logger.info("Plotting: %s  |  Best model: %s  (cv_R²=%.4f)",
                    target, reg_name, meta.get("cv_r2", float("nan")))

        plot_measured_vs_predicted(df_comp, component, target, pipeline, out_dir)
        plot_all_temps_overlay(df_comp, component, target, pipeline, out_dir)
        plot_actual_vs_predicted_scatter(df_comp, component, target, pipeline, out_dir)
        plot_interp_extrap_demo(df_comp, component, target, pipeline, out_dir)
        plot_2d_heatmap(df_comp, component, target, pipeline, out_dir)

    # --- Leaderboard plot -------------------------------------------------
    plot_leaderboard(component, out_dir)

    # --- Query demo -------------------------------------------------------
    if query_freq is not None and query_temp is not None:
        print("\n" + "=" * 60)
        print(f"QUERY DEMO  –  Component: {component}")
        print(f"  Frequency = {query_freq} GHz  |  Temperature = {query_temp} °C")
        print("=" * 60)
        for target in target_cols:
            try:
                result = query_model(component, target, query_freq, query_temp)
                print(f"  {target:20s} → {result['predicted_value']:10.4f} {result['unit']}"
                      f"   [{result['regressor']}  cv_R²={result['cv_r2']:.4f}]")
            except FileNotFoundError:
                pass
        print("=" * 60)
    else:
        # Default demo at mid-range freq and interpolated temperature
        demo_freq = round((df_comp["Frequency_GHz"].min() + df_comp["Frequency_GHz"].max()) / 2, 2)
        demo_temp = 50.0  # interpolated (not in measured set)
        print("\n" + "=" * 60)
        print(f"INTERPOLATION QUERY DEMO  –  Component: {component}")
        print(f"  Frequency = {demo_freq} GHz  |  Temperature = {demo_temp} °C  (interpolated)")
        print("=" * 60)
        for target in target_cols:
            try:
                result = query_model(component, target, demo_freq, demo_temp)
                print(f"  {target:20s} → {result['predicted_value']:10.4f} {result['unit']}"
                      f"   [{result['regressor']}  cv_R²={result['cv_r2']:.4f}]")
            except FileNotFoundError:
                pass
        print("=" * 60)

    logger.info("All plots saved → %s", out_dir)
    return out_dir


if __name__ == "__main__":
    args = parse_args()
    run(
        component=args.component,
        targets=args.targets,
        query_freq=args.query_freq,
        query_temp=args.query_temp,
    )
