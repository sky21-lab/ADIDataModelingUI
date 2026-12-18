"""
Operation 4: Continuous-Time Laplace Transfer Function Fitting
==============================================================
Fits continuous-time rational Laplace transfer functions H(s) = B(s) / A(s)
for each RF S-parameter (S11, S21, S12, S22) from Frequency, Sxy_Mag (dB),
and Sxy_Phase (deg).

Mathematical Formulation:
  1. Frequency response conversion:
       H_meas(jω) = 10^(Mag_dB / 20) * exp(j * Phase_deg * π / 180)
  2. Rational Transfer Function:
       H(s) = (b_m * s^m + ... + b_1 * s + b_0) / (s^n + a_{n-1} * s^{n-1} + ... + a_0)
  3. Frequency normalization:
       s_n = s / ω_0  (prevents ill-conditioning from GHz frequencies)
  4. Optimization:
       Sanathanan-Koerner (SK) iterative weighted rational least-squares,
       followed by non-linear least-squares refinement and pole-stabilization
       (guarantees all poles have Re(p) < 0 in the Left Half Plane).
  5. Symbolic representation:
       Generates exact algebraic H(s) formula via SymPy.
  6. Visual validation:
       Generates Bode magnitude & phase overlays, residuals, and s-plane pole-zero plots.

Usage:
    python op4_laplace_transfer_function.py [--component ADPA9005AEHZ]
                                           [--temperature 25.0]
                                           [--num-order 4]
                                           [--den-order 5]
"""

# ---------------------------------------------------------------------------
# Standard Library
# ---------------------------------------------------------------------------
import argparse
import json
import logging
import pickle
import sys
import warnings
from pathlib import Path

# ---------------------------------------------------------------------------
# Mathematical & Scientific Packages
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
from scipy import signal, optimize, linalg
import sympy as sp

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# ---------------------------------------------------------------------------
# Logging Setup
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
BASE_DIR = Path(__file__).resolve().parent
MERGED_DIR = BASE_DIR / "MergedData"
MODELS_DIR = BASE_DIR / "Models"
PLOTS_DIR = BASE_DIR / "Plots"

S_PORTS = ["S11", "S21", "S12", "S22"]


# ===========================================================================
# Mathematical Core: Rational Least-Squares & SK Iteration
# ===========================================================================

def fit_laplace_transfer_function(
    freq_ghz: np.ndarray,
    mag_db: np.ndarray,
    phase_deg: np.ndarray,
    num_order: int = 4,
    den_order: int = 5,
    max_sk_iter: int = 15,
    enforce_stability: bool = True,
    f_norm_ghz: float | None = None,
) -> dict:
    """
    Fits continuous-time Laplace rational transfer function H(s) = B(s)/A(s).

    Parameters:
      freq_ghz: Frequencies in GHz (N_points,)
      mag_db: Magnitude in dB (N_points,)
      phase_deg: Phase in degrees (N_points,)
      num_order: Order m of numerator polynomial B(s)
      den_order: Order n of denominator polynomial A(s), requires n >= m
      max_sk_iter: Iterations of Sanathanan-Koerner weighting
      enforce_stability: Guarantee all poles reside in Left Half Plane Re(p) < 0
      f_norm_ghz: Normalization frequency to avoid float overflow (default: max(freq))

    Returns:
      dict with fitted coefficients, poles, zeros, metrics, and evaluator function.
    """
    if den_order < num_order:
        raise ValueError(f"Denominator order ({den_order}) must be >= numerator order ({num_order}) for proper transfer function.")

    # Convert to complex frequency response
    mag_lin = 10.0 ** (mag_db / 20.0)
    phase_rad = np.deg2rad(phase_deg)
    H_meas = mag_lin * np.exp(1j * phase_rad)

    # Frequency normalization: s_bar = j * w_bar = j * (f / f_norm)
    if f_norm_ghz is None:
        f_norm_ghz = float(np.max(freq_ghz))
    w_norm = freq_ghz / f_norm_ghz
    s_norm = 1j * w_norm

    N_pts = len(freq_ghz)
    m = num_order
    n = den_order

    # Initial weights for Levi formulation
    W = np.ones(N_pts, dtype=float)
    a_coeffs = np.zeros(n + 1, dtype=float)
    b_coeffs = np.zeros(m + 1, dtype=float)

    # Vandermonde-like matrix blocks:
    # B(s) = b_m*s^m + ... + b_0
    # A(s) = s^n + a_{n-1}*s^{n-1} + ... + a_0   (monic: a_n = 1)
    # Equation: B(s_k) - H_k * A(s_k) = 0
    # => b_m*s^m + ... + b_0 - H_k*(a_{n-1}*s^{n-1} + ... + a_0) = H_k * s^n
    powers_s_num = np.column_stack([s_norm ** p for p in range(m, -1, -1)])  # (N_pts, m+1)
    powers_s_den = np.column_stack([s_norm ** p for p in range(n - 1, -1, -1)])  # (N_pts, n)

    for iteration in range(max_sk_iter):
        # Weighted design matrix
        A_block_num = powers_s_num * W[:, None]
        A_block_den = -powers_s_den * (H_meas * W)[:, None]
        A_matrix = np.hstack([A_block_num, A_block_den])

        # Complex equations -> stack real and imaginary parts
        A_real = np.vstack([np.real(A_matrix), np.imag(A_matrix)])
        rhs = (H_meas * (s_norm ** n)) * W
        rhs_real = np.concatenate([np.real(rhs), np.imag(rhs)])

        # Solve linear least squares
        sol, residuals, rank, s_vals = linalg.lstsq(A_real, rhs_real)
        b_coeffs = sol[: m + 1]
        a_rem = sol[m + 1 :]
        a_coeffs = np.concatenate([[1.0], a_rem])

        # Evaluate denominator on grid for new Sanathanan-Koerner weights: W = 1 / |A(s)|
        A_eval = np.polyval(a_coeffs, s_norm)
        W_new = 1.0 / np.clip(np.abs(A_eval), 1e-6, 1e6)
        W = W_new / np.mean(W_new)

    # -----------------------------------------------------------------------
    # Non-Linear Refinement
    # -----------------------------------------------------------------------
    try:
        def _nl_res(params):
            b_ = params[: m + 1]
            a_ = np.concatenate([[1.0], params[m + 1 :]])
            H_cand = np.polyval(b_, s_norm) / np.polyval(a_, s_norm)
            diff = H_cand - H_meas
            return np.concatenate([np.real(diff), np.imag(diff)])

        init_p = np.concatenate([b_coeffs, a_coeffs[1:]])
        opt = optimize.least_squares(_nl_res, init_p, max_nfev=80, ftol=1e-4, method="lm")
        if opt.success:
            b_c = opt.x[: m + 1]
            a_c = np.concatenate([[1.0], opt.x[m + 1 :]])
            p_c = np.roots(a_c)
            if not enforce_stability or np.all(np.real(p_c) < 0.02):
                b_coeffs = b_c
                a_coeffs = a_c
    except Exception:
        pass

    # -----------------------------------------------------------------------
    # Pole-Zero Analysis & Stability Enforcement
    # -----------------------------------------------------------------------
    poles = np.roots(a_coeffs)
    zeros = np.roots(b_coeffs)

    if enforce_stability:
        # Reflect unstable poles into the Left Half Plane (Re(p) < 0)
        unstable_mask = np.real(poles) > 0
        if np.any(unstable_mask):
            logger.info("    Reflecting %d unstable poles into Left-Half-Plane for stability.", np.sum(unstable_mask))
            poles = np.where(np.real(poles) > 0, -np.abs(np.real(poles)) + 1j * np.imag(poles), poles)
            # Reconstruct denominator polynomial from stable poles
            a_coeffs = np.real(np.poly(poles))

            # Re-fit numerator with fixed stable denominator
            A_eval = np.polyval(a_coeffs, s_norm)
            A_block_num = powers_s_num / A_eval[:, None]
            A_real = np.vstack([np.real(A_block_num), np.imag(A_block_num)])
            rhs_real = np.concatenate([np.real(H_meas), np.imag(H_meas)])
            b_coeffs, _, _, _ = linalg.lstsq(A_real, rhs_real)
            zeros = np.roots(b_coeffs)

    # -----------------------------------------------------------------------
    # Evaluate Fitted Frequency Response
    # -----------------------------------------------------------------------
    H_fit = np.polyval(b_coeffs, s_norm) / np.polyval(a_coeffs, s_norm)
    fit_mag_db = 20.0 * np.log10(np.clip(np.abs(H_fit), 1e-12, None))
    fit_phase_deg = np.rad2deg(np.angle(H_fit))

    # Compute fit quality metrics
    # Magnitude R² and RMSE
    ss_tot_mag = np.sum((mag_db - np.mean(mag_db)) ** 2)
    ss_res_mag = np.sum((mag_db - fit_mag_db) ** 2)
    r2_mag = 1.0 - (ss_res_mag / ss_tot_mag) if ss_tot_mag > 0 else 0.0
    rmse_mag = float(np.sqrt(np.mean((mag_db - fit_mag_db) ** 2)))

    # Phase RMSE and R²
    # Unwrap phase error to handle ±180° wrapping
    phase_diff = np.remainder(phase_deg - fit_phase_deg + 180.0, 360.0) - 180.0
    rmse_phase = float(np.sqrt(np.mean(phase_diff ** 2)))
    ss_tot_phase = np.sum((phase_deg - np.mean(phase_deg)) ** 2)
    ss_res_phase = np.sum(phase_diff ** 2)
    r2_phase = 1.0 - (ss_res_phase / ss_tot_phase) if ss_tot_phase > 0 else 0.0

    is_stable = bool(np.all(np.real(poles) < 0))

    # -----------------------------------------------------------------------
    # Symbolic Expression via SymPy
    # -----------------------------------------------------------------------
    s_sym = sp.Symbol("s", complex=True)
    sn_sym = sp.Symbol("s_n", complex=True)
    
    # Polynomials in normalized variable s_n = s / omega_0
    poly_b = sum(float(b) * (sn_sym ** (m - i)) for i, b in enumerate(b_coeffs))
    poly_a = sum(float(a) * (sn_sym ** (n - i)) for i, a in enumerate(a_coeffs))
    H_sn_sym = sp.simplify(poly_b / poly_a)

    return {
        "num_coeffs": b_coeffs.tolist(),
        "den_coeffs": a_coeffs.tolist(),
        "num_order": m,
        "den_order": n,
        "f_norm_ghz": f_norm_ghz,
        "poles_norm": [(float(np.real(p)), float(np.imag(p))) for p in poles],
        "zeros_norm": [(float(np.real(z)), float(np.imag(z))) for z in zeros],
        "is_stable": is_stable,
        "r2_mag": round(float(r2_mag), 4),
        "rmse_mag_db": round(float(rmse_mag), 4),
        "r2_phase": round(float(r2_phase), 4),
        "rmse_phase_deg": round(float(rmse_phase), 4),
        "H_fit_complex": H_fit,
        "fit_mag_db": fit_mag_db,
        "fit_phase_deg": fit_phase_deg,
        "sympy_expr_str": str(H_sn_sym),
        "sympy_expr_latex": sp.latex(H_sn_sym),
    }


def evaluate_transfer_function(
    fit_result: dict,
    query_freq_ghz: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates the fitted continuous Laplace transfer function H(s) at arbitrary frequency.

    Returns:
      (H_complex, mag_dB, phase_deg)
    """
    freqs = np.atleast_1d(query_freq_ghz)
    s_norm = 1j * (freqs / fit_result["f_norm_ghz"])
    b = fit_result["num_coeffs"]
    a = fit_result["den_coeffs"]
    H_val = np.polyval(b, s_norm) / np.polyval(a, s_norm)
    mag_db = 20.0 * np.log10(np.clip(np.abs(H_val), 1e-12, None))
    phase_deg = np.rad2deg(np.angle(H_val))
    if np.isscalar(query_freq_ghz):
        return H_val[0], float(mag_db[0]), float(phase_deg[0])
    return H_val, mag_db, phase_deg


# ===========================================================================
# Plotting Functions for Operation 4
# ===========================================================================

def plot_laplace_bode_and_pz(
    freq_ghz: np.ndarray,
    mag_meas: np.ndarray,
    phase_meas: np.ndarray,
    fit_res: dict,
    component: str,
    s_param: str,
    temp_c: float,
    out_dir: Path,
) -> Path:
    """
    Generates a 3-panel figure:
      1. Bode Magnitude overlay (Measured vs Laplace TF) & Residuals
      2. Bode Phase overlay & Phase Residuals
      3. s-plane Pole-Zero Constellation Map
    """
    fig = plt.figure(figsize=(15, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.0], height_ratios=[1.0, 1.0])

    ax_mag = fig.add_subplot(gs[0, 0])
    ax_phase = fig.add_subplot(gs[1, 0], sharex=ax_mag)
    ax_pz = fig.add_subplot(gs[:, 1])

    # Dense frequency for smooth continuous curve
    freq_dense = np.linspace(freq_ghz.min(), freq_ghz.max(), 600)
    _, fit_mag_dense, fit_phase_dense = evaluate_transfer_function(fit_res, freq_dense)

    # 1. Magnitude Panel
    ax_mag.plot(freq_ghz, mag_meas, "o", markersize=3, color="#0284C7", alpha=0.6, label="Measured Data")
    ax_mag.plot(freq_dense, fit_mag_dense, "-", lw=2.0, color="#D97706", label=f"Laplace TF Order ({fit_res['num_order']}/{fit_res['den_order']})")
    ax_mag.set_title(f"{component} | {s_param} @ {temp_c}°C – Laplace TF Magnitude Response", fontsize=11, fontweight="bold")
    ax_mag.set_ylabel(f"{s_param} Magnitude (dB)")
    ax_mag.legend(loc="best", fontsize=8)
    ax_mag.grid(True, alpha=0.3)
    ax_mag.xaxis.set_minor_locator(AutoMinorLocator())
    ax_mag.yaxis.set_minor_locator(AutoMinorLocator())

    # Text box with fit metrics
    metrics_str = f"Mag R²: {fit_res['r2_mag']:.4f}\nMag RMSE: {fit_res['rmse_mag_db']:.3f} dB\nStable: {fit_res['is_stable']}"
    ax_mag.text(0.03, 0.08, metrics_str, transform=ax_mag.transAxes,
                bbox=dict(boxstyle="round,pad=0.4", fc="#FEF3C7", ec="#D97706", alpha=0.9), fontsize=8)

    # 2. Phase Panel
    ax_phase.plot(freq_ghz, phase_meas, "o", markersize=3, color="#0284C7", alpha=0.6, label="Measured Phase")
    ax_phase.plot(freq_dense, fit_phase_dense, "-", lw=2.0, color="#10B981", label="Laplace TF Phase")
    ax_phase.set_title(f"{s_param} Phase Response", fontsize=11, fontweight="bold")
    ax_phase.set_xlabel("Frequency (GHz)")
    ax_phase.set_ylabel(f"{s_param} Phase (deg)")
    ax_phase.legend(loc="best", fontsize=8)
    ax_phase.grid(True, alpha=0.3)
    ax_phase.xaxis.set_minor_locator(AutoMinorLocator())
    ax_phase.yaxis.set_minor_locator(AutoMinorLocator())

    # 3. Pole-Zero Constellation Map in the s-plane
    poles_real = [p[0] for p in fit_res["poles_norm"]]
    poles_imag = [p[1] for p in fit_res["poles_norm"]]
    zeros_real = [z[0] for z in fit_res["zeros_norm"]]
    zeros_imag = [z[1] for z in fit_res["zeros_norm"]]

    ax_pz.axvline(0, color="#DC2626", lw=1.5, ls="--", label="Stability Boundary (Re=0)")
    ax_pz.axhline(0, color="gray", lw=0.8, ls=":")

    # Shading for stable Left Half Plane
    all_real = poles_real + zeros_real + [0]
    all_imag = poles_imag + zeros_imag + [0]
    max_r = max(np.max(np.abs(all_real)) * 1.3, 1.2)
    max_i = max(np.max(np.abs(all_imag)) * 1.3, 1.2)

    ax_pz.axvspan(-max_r * 2, 0, color="#DCFCE7", alpha=0.4, label="Stable Region Re(s) < 0")

    if poles_real:
        ax_pz.scatter(poles_real, poles_imag, s=90, marker="x", color="#DC2626", lw=2.5, label=f"Poles (n={fit_res['den_order']})")
    if zeros_real:
        ax_pz.scatter(zeros_real, zeros_imag, s=70, marker="o", facecolors="none", edgecolors="#2563EB", lw=2.0, label=f"Zeros (m={fit_res['num_order']})")

    ax_pz.set_xlim(-max_r, max_r)
    ax_pz.set_ylim(-max_i, max_i)
    ax_pz.set_title(f"Normalized s-Plane Pole-Zero Constellation (s_n = s/ω_0)\nω_0 = 2π × {fit_res['f_norm_ghz']:.1f} GHz", fontsize=10, fontweight="bold")
    ax_pz.set_xlabel("Real Axis Re(s_n) [σ]")
    ax_pz.set_ylabel("Imag Axis Im(s_n) [jω]")
    ax_pz.grid(True, alpha=0.3)
    ax_pz.legend(loc="lower right", fontsize=8)

    fname = out_dir / f"{s_param}_{temp_c:.0f}degC__laplace_tf.png"
    fig.savefig(fname, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("  Saved Laplace plot → %s", fname.name)
    return fname


def plot_all_ports_laplace_summary(
    results_map: dict,
    component: str,
    temp_c: float,
    out_dir: Path,
) -> Path:
    """
    Generates a 4-panel comparison of all 4 S-parameters (S11, S21, S12, S22)
    fitted with continuous-time Laplace transfer functions.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    coords = {"S11": (0, 0), "S21": (1, 0), "S12": (0, 1), "S22": (1, 1)}

    for s_param, (row, col) in coords.items():
        if s_param not in results_map:
            continue
        ax = axes[row, col]
        data = results_map[s_param]
        freq = data["freq"]
        meas_mag = data["meas_mag"]
        fit_res = data["fit"]

        freq_dense = np.linspace(freq.min(), freq.max(), 500)
        _, fit_dense, _ = evaluate_transfer_function(fit_res, freq_dense)

        ax.plot(freq, meas_mag, "o", markersize=2.5, alpha=0.5, color="#0284C7", label="Measured")
        ax.plot(freq_dense, fit_dense, "-", lw=2.0, color="#DC2626", label=f"H(s) Order {fit_res['num_order']}/{fit_res['den_order']}")
        ax.set_title(f"{s_param} Magnitude (dB) – Laplace Fit (R²={fit_res['r2_mag']:.4f})", fontweight="bold", fontsize=10)
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel(f"{s_param} (dB)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"{component} | T = {temp_c}°C – 4-Port Continuous-Time Laplace Transfer Functions", fontsize=13, fontweight="bold")
    fname = out_dir / f"All_Ports_{temp_c:.0f}degC__laplace_summary.png"
    fig.savefig(fname, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("  Saved 4-port summary plot → %s", fname.name)
    return fname


# ===========================================================================
# Main Execution Routine
# ===========================================================================

def run_operation_4(
    component: str = "ADPA9005AEHZ",
    temperature_c: float = 25.0,
    num_order: int = 4,
    den_order: int = 5,
    enforce_stability: bool = True,
) -> dict:
    """
    Executes Operation 4:
      1. Loads merged composite dataset for the component.
      2. Filters for the designated temperature.
      3. Fits continuous-time Laplace rational transfer functions for S11, S21, S12, S22.
      4. Saves models, symbolic expressions, and pole-zero metrics.
      5. Generates high-resolution Bode and s-plane constellation plots.
    """
    comp_file = MERGED_DIR / f"{component}_merged.csv"
    if not comp_file.exists():
        comp_file = MERGED_DIR / "composite_dataset.csv"
        if not comp_file.exists():
            logger.error("Dataset not found. Run op1_merge_datasets.py first.")
            sys.exit(1)

    df = pd.read_csv(comp_file)
    df = df[df["component"] == component]

    # Available temperatures
    available_temps = sorted(df["temperature_C"].dropna().unique().tolist())
    if temperature_c not in available_temps:
        nearest_temp = min(available_temps, key=lambda t: abs(t - temperature_c))
        logger.warning("Temperature %.1f°C not measured. Using nearest discrete operating point: %.1f°C",
                       temperature_c, nearest_temp)
        temperature_c = nearest_temp

    df_temp = df[df["temperature_C"] == temperature_c].sort_values("Frequency_GHz").copy()
    freq_ghz = df_temp["Frequency_GHz"].values

    # Output directories
    out_models_dir = MODELS_DIR / component / "laplace_tf"
    out_plots_dir = PLOTS_DIR / component / "laplace_tf"
    out_models_dir.mkdir(parents=True, exist_ok=True)
    out_plots_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("OPERATION 4: Continuous-Time Laplace Transfer Function Modeling")
    logger.info("Component   : %s", component)
    logger.info("Temperature : %.1f °C", temperature_c)
    logger.info("Order (m/n) : Num=%d / Den=%d", num_order, den_order)
    logger.info("Frequencies : %.3f – %.3f GHz (%d points)", freq_ghz.min(), freq_ghz.max(), len(freq_ghz))
    logger.info("=" * 70)

    results_summary = {}
    plot_data_map = {}

    for s_param in S_PORTS:
        mag_col = f"{s_param}_Mag_dB"
        phase_col = f"{s_param}_Phase_deg"

        if mag_col not in df_temp.columns or phase_col not in df_temp.columns:
            logger.warning("Columns for %s not found – skipping.", s_param)
            continue

        mag_meas = df_temp[mag_col].values
        phase_meas = df_temp[phase_col].values

        logger.info("Fitting Laplace Transfer Function H(s) for %s ...", s_param)
        fit_res = fit_laplace_transfer_function(
            freq_ghz=freq_ghz,
            mag_db=mag_meas,
            phase_deg=phase_meas,
            num_order=num_order,
            den_order=den_order,
            enforce_stability=enforce_stability,
        )

        logger.info("  %s Fit: Mag R² = %.4f (RMSE = %.3f dB), Phase R² = %.4f (RMSE = %.3f°), Stable = %s",
                    s_param, fit_res["r2_mag"], fit_res["rmse_mag_db"],
                    fit_res["r2_phase"], fit_res["rmse_phase_deg"], fit_res["is_stable"])

        # Save individual model
        model_file = out_models_dir / f"{s_param}_{temperature_c:.0f}degC__laplace_tf.pkl"
        with open(model_file, "wb") as fh:
            pickle.dump(fit_res, fh)

        # Plot Bode & Pole-Zero map
        plot_laplace_bode_and_pz(
            freq_ghz=freq_ghz,
            mag_meas=mag_meas,
            phase_meas=phase_meas,
            fit_res=fit_res,
            component=component,
            s_param=s_param,
            temp_c=temperature_c,
            out_dir=out_plots_dir,
        )

        results_summary[s_param] = {
            "num_order": fit_res["num_order"],
            "den_order": fit_res["den_order"],
            "r2_mag": fit_res["r2_mag"],
            "rmse_mag_db": fit_res["rmse_mag_db"],
            "r2_phase": fit_res["r2_phase"],
            "rmse_phase_deg": fit_res["rmse_phase_deg"],
            "is_stable": fit_res["is_stable"],
            "sympy_H_s": fit_res["sympy_expr_str"],
            "model_file": str(model_file),
        }

        plot_data_map[s_param] = {
            "freq": freq_ghz,
            "meas_mag": mag_meas,
            "fit": fit_res,
        }

    # Summary 4-port plot
    plot_all_ports_laplace_summary(
        results_map=plot_data_map,
        component=component,
        temp_c=temperature_c,
        out_dir=out_plots_dir,
    )

    # Persist JSON summary
    summary_file = out_models_dir / f"laplace_summary_{temperature_c:.0f}degC.json"
    with open(summary_file, "w", encoding="utf-8") as fh:
        json.dump(results_summary, fh, indent=2)

    logger.info("=" * 70)
    logger.info("Operation 4 completed successfully.")
    logger.info("Models saved → %s", out_models_dir)
    logger.info("Plots saved  → %s", out_plots_dir)
    logger.info("=" * 70)

    # Print summary table
    print("\n" + "=" * 82)
    print(f"OPERATION 4 SUMMARY: Continuous-Time Laplace Transfer Function Models ({component} @ {temperature_c}°C)")
    print("=" * 82)
    print(f"{'Port':<6} | {'Order (m/n)':<11} | {'Mag R²':>8} | {'Mag RMSE (dB)':>14} | {'Phase R²':>9} | {'Stable':<7}")
    print("-" * 82)
    for p, inf in results_summary.items():
        print(f"{p:<6} | {inf['num_order']}/{inf['den_order']:<9} | {inf['r2_mag']:>8.4f} | {inf['rmse_mag_db']:>14.3f} | {inf['r2_phase']:>9.4f} | {str(inf['is_stable']):<7}")
    print("=" * 82 + "\n")

    return results_summary


def parse_args():
    parser = argparse.ArgumentParser(description="Operation 4 – Continuous-Time Laplace Transfer Function Fitting")
    parser.add_argument("--component", default="ADPA9005AEHZ", help="RF Component directory name")
    parser.add_argument("--temperature", type=float, default=25.0, help="Operating temperature (°C)")
    parser.add_argument("--num-order", type=int, default=4, help="Numerator order m of B(s) (default: 4)")
    parser.add_argument("--den-order", type=int, default=5, help="Denominator order n of A(s) (default: 5)")
    parser.add_argument("--no-stability", action="store_true", help="Disable automatic pole stabilization")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_operation_4(
        component=args.component,
        temperature_c=args.temperature,
        num_order=args.num_order,
        den_order=args.den_order,
        enforce_stability=not args.no_stability,
    )
