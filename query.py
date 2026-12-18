"""
query.py – Fast S-Parameter Query Interface (Interpolation & Extrapolation)
===========================================================================
Allows querying Sxy_Mag and Sxy_Phase at any specified Frequency (GHz) and
Operating Temperature (°C) using the best-performing trained ML pipeline.

Features:
  - Queries individual parameters (e.g., S21, S11, S12, S22) or all 4 ports at once
  - Automatically identifies whether query is an INTERPOLATION or EXTRAPOLATION
  - Interactive REPL mode for swift real-time exploratory evaluation
  - Batch queries via CSV or list input

Usage examples:
  # Query S21 (Mag & Phase) at 12.5 GHz and 50 °C (interpolation):
  python query.py --freq 12.5 --temp 50.0 --param S21

  # Query all S-parameters at 28.0 GHz and -50 °C (extrapolation):
  python query.py --freq 28.0 --temp -50.0 --all

  # Interactive prompt mode:
  python query.py --interactive
"""

import argparse
import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd

from op3_plots_and_query import query_model, load_best_model, ALL_TARGET_COLS, MERGED_DIR

# Measured bounds for ADPA9005AEHZ (derived from dataset)
# Can be dynamically loaded from merged composite summary
def get_component_bounds(component: str = "ADPA9005AEHZ"):
    summary_path = MERGED_DIR / "merge_summary.csv"
    if summary_path.exists():
        df = pd.read_csv(summary_path)
        comp_df = df[df["component"] == component]
        if not comp_df.empty:
            return {
                "freq_min": float(comp_df["freq_min_GHz"].min()),
                "freq_max": float(comp_df["freq_max_GHz"].max()),
                "temp_min": float(comp_df["temperature_C"].min()),
                "temp_max": float(comp_df["temperature_C"].max()),
                "temps": sorted(comp_df["temperature_C"].unique().tolist()),
            }
    return {
        "freq_min": 0.01,
        "freq_max": 50.0,
        "temp_min": -40.0,
        "temp_max": 85.0,
        "temps": [-40.0, 25.0, 85.0],
    }


def classify_operating_point(freq: float, temp: float, bounds: dict) -> str:
    tags = []
    if freq < bounds["freq_min"] or freq > bounds["freq_max"]:
        tags.append(f"Freq Extrapolation [{bounds['freq_min']}..{bounds['freq_max']} GHz]")
    else:
        tags.append("Freq In-Range")

    if temp in bounds["temps"]:
        tags.append(f"Measured Discrete Temp ({temp}°C)")
    elif bounds["temp_min"] <= temp <= bounds["temp_max"]:
        tags.append(f"Temp Interpolation [{bounds['temp_min']}..{bounds['temp_max']}°C]")
    else:
        tags.append(f"Temp Extrapolation [Measured: {bounds['temp_min']}..{bounds['temp_max']}°C]")

    return " | ".join(tags)


def query_s_parameter(component: str, s_param: str, freq: float, temp: float):
    s_param = s_param.upper()
    mag_target = f"{s_param}_Mag_dB"
    phase_target = f"{s_param}_Phase_deg"

    bounds = get_component_bounds(component)
    point_type = classify_operating_point(freq, temp, bounds)

    print("\n" + "=" * 65)
    print(f"QUERY REPORT: Component = {component} | Parameter = {s_param}")
    print(f"Operating Point: Freq = {freq:.4f} GHz, Temp = {temp:.1f} °C")
    print(f"Status: {point_type}")
    print("-" * 65)
    print(f"{'Target':<16} | {'Value':>12} {'Unit':<4} | {'Model':<22} | {'CV R²':>7}")
    print("-" * 65)

    for target in [mag_target, phase_target]:
        try:
            res = query_model(component, target, freq, temp)
            r2_str = f"{res['cv_r2']:.4f}" if res['cv_r2'] is not None else "N/A"
            print(f"{target:<16} | {res['predicted_value']:>12.4f} {res['unit']:<4} | {res['regressor']:<22} | {r2_str:>7}")
        except FileNotFoundError as err:
            print(f"{target:<16} | {'NOT TRAINED':>12}      | {'Run op2 to train':<22} | {'-':>7}")
        except Exception as e:
            print(f"{target:<16} | ERROR: {e}")

    print("=" * 65 + "\n")


def query_all_ports(component: str, freq: float, temp: float):
    ports = ["S11", "S21", "S12", "S22"]
    bounds = get_component_bounds(component)
    point_type = classify_operating_point(freq, temp, bounds)

    print("\n" + "=" * 78)
    print(f"FULL S-PARAMETER MATRIX: Component = {component}")
    print(f"Operating Point: Frequency = {freq:.4f} GHz | Temperature = {temp:.1f} °C")
    print(f"Evaluation Mode: {point_type}")
    print("=" * 78)
    print(f"{'S-Param':<8} | {'Magnitude (dB)':>14} | {'Phase (deg)':>14} | {'Models Used':<32}")
    print("-" * 78)

    for p in ports:
        mag_col = f"{p}_Mag_dB"
        phase_col = f"{p}_Phase_deg"
        mag_val_str = "N/A"
        phase_val_str = "N/A"
        models_str = ""

        try:
            r_mag = query_model(component, mag_col, freq, temp)
            mag_val_str = f"{r_mag['predicted_value']:.4f} dB"
            models_str += f"{r_mag['regressor'][:14]}"
        except Exception:
            mag_val_str = "Missing"

        try:
            r_phase = query_model(component, phase_col, freq, temp)
            phase_val_str = f"{r_phase['predicted_value']:.4f}°"
            if models_str:
                models_str += f" / {r_phase['regressor'][:14]}"
            else:
                models_str = r_phase['regressor'][:14]
        except Exception:
            phase_val_str = "Missing"

        print(f"{p:<8} | {mag_val_str:>14} | {phase_val_str:>14} | {models_str:<32}")

    print("=" * 78 + "\n")


def interactive_mode(component: str):
    bounds = get_component_bounds(component)
    print("\n" + "#" * 60)
    print(f" INTERACTIVE RF S-PARAMETER QUERY CONSOLE ({component})")
    print(f" Measured Frequency Range: {bounds['freq_min']} GHz to {bounds['freq_max']} GHz")
    print(f" Measured Temperatures  : {bounds['temps']} °C")
    print(" Type 'quit' or 'exit' to return to terminal.")
    print("#" * 60)

    while True:
        try:
            inp = input("\nEnter Freq(GHz), Temp(°C) [or 'all 12.5 50', 'S21 10.0 25']: ").strip()
            if not inp or inp.lower() in ["q", "quit", "exit"]:
                print("Exiting interactive console.")
                break

            parts = inp.replace(",", " ").split()
            if len(parts) == 2:
                # freq, temp -> query all ports
                freq = float(parts[0])
                temp = float(parts[1])
                query_all_ports(component, freq, temp)
            elif len(parts) >= 3:
                param = parts[0]
                freq = float(parts[1])
                temp = float(parts[2])
                if param.lower() == "all":
                    query_all_ports(component, freq, temp)
                else:
                    query_s_parameter(component, param, freq, temp)
            else:
                print("Invalid format. Please enter: <Frequency_GHz> <Temperature_C> or <Sxy> <Freq> <Temp>")
        except KeyboardInterrupt:
            print("\nExiting.")
            break
        except Exception as exc:
            print(f"Error: {exc}")


def main():
    parser = argparse.ArgumentParser(description="Query Sxy_Mag and Sxy_Phase from Tuned RF Models")
    parser.add_argument("--component", default="ADPA9005AEHZ", help="Component folder name (default: ADPA9005AEHZ)")
    parser.add_argument("--param", default="S21", choices=["S11", "S21", "S12", "S22"], help="S-parameter to query")
    parser.add_argument("--freq", type=float, default=None, help="Operating Frequency in GHz")
    parser.add_argument("--temp", type=float, default=None, help="Operating Temperature in °C")
    parser.add_argument("--all", action="store_true", help="Query all 4 S-parameters (S11, S21, S12, S22)")
    parser.add_argument("-i", "--interactive", action="store_true", help="Launch interactive query prompt")

    args = parser.parse_args()

    if args.interactive:
        interactive_mode(args.component)
        return

    if args.freq is None or args.temp is None:
        if args.interactive:
            interactive_mode(args.component)
        else:
            print("\nUsage example:")
            print("  python query.py --freq 10.0 --temp 45.0 --param S21")
            print("  python query.py --freq 10.0 --temp 45.0 --all")
            print("  python query.py --interactive")
            parser.print_help()
            sys.exit(1)

    if args.all:
        query_all_ports(args.component, args.freq, args.temp)
    else:
        query_s_parameter(args.component, args.param, args.freq, args.temp)


if __name__ == "__main__":
    main()

