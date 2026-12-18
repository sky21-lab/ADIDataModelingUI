"""
Operation 1: Merge Individual S-Parameter Data Files into One Composite Dataset
================================================================================
Reads all .s2p files from each component folder inside 'Datasets/', parses the
Touchstone-format data, extracts the temperature from the header, adds component
name and temperature as features, and writes a merged CSV for each component and
one global composite CSV.

Usage:
    python op1_merge_datasets.py
"""

# ---------------------------------------------------------------------------
# Standard Library
# ---------------------------------------------------------------------------
import os
import re
import sys
import logging
from pathlib import Path

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_DIR       = Path(__file__).resolve().parent
DATASETS_DIR   = BASE_DIR / "Datasets"
OUTPUT_DIR     = BASE_DIR / "MergedData"
COMPOSITE_FILE = OUTPUT_DIR / "composite_dataset.csv"

# Column names matching the Touchstone DB (Mag dB / Phase deg format)
S2P_COLUMNS = [
    "Frequency_GHz",
    "S11_Mag_dB", "S11_Phase_deg",
    "S21_Mag_dB", "S21_Phase_deg",
    "S12_Mag_dB", "S12_Phase_deg",
    "S22_Mag_dB", "S22_Phase_deg",
]

# ---------------------------------------------------------------------------
# Helper: parse temperature from .s2p comment header
# ---------------------------------------------------------------------------
_TEMP_PATTERN = re.compile(
    r"Temperature\s*=\s*([+-]?\d+(?:\.\d+)?)\s*C",
    re.IGNORECASE,
)

def extract_temperature(filepath: Path) -> float | None:
    """Return the numeric temperature value found in the file's comment lines."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            # Comment lines start with '!' or '"!' (some files quote the first line)
            is_comment = stripped.startswith("!") or stripped.startswith('"!')
            if is_comment:
                match = _TEMP_PATTERN.search(stripped)
                if match:
                    return float(match.group(1))
            elif stripped.startswith("#"):
                # Option line reached – stop
                break
            # Allow blank lines inside header; stop only on actual data lines
            elif stripped and not is_comment:
                break
    return None


def fallback_temperature_from_filename(filepath: Path) -> float | None:
    """
    Fallback: guess temperature from filename patterns like
    _25degC, _M40degC (M → minus), _85degC.
    """
    name = filepath.stem.upper()
    # Match optional leading 'M' for minus, then digits, then 'DEGC'
    m = re.search(r"_?(M?)(\d+)DEGC", name)
    if m:
        sign = -1 if m.group(1) == "M" else 1
        return sign * float(m.group(2))
    return None

# ---------------------------------------------------------------------------
# Helper: parse a single .s2p file
# ---------------------------------------------------------------------------
_OPTION_PATTERN = re.compile(r"^#\s*(\w+)\s+S\s+(\w+)\s+R\s+(\d+)", re.IGNORECASE)

def parse_s2p(filepath: Path) -> pd.DataFrame:
    """
    Parse a Touchstone S2P file and return a tidy DataFrame with columns:
    Frequency_GHz, S11_Mag_dB, S11_Phase_deg, S21_Mag_dB, S21_Phase_deg,
    S12_Mag_dB, S12_Phase_deg, S22_Mag_dB, S22_Phase_deg.
    Handles Hz / kHz / MHz / GHz option lines.
    """
    freq_scale = 1e9  # default assume GHz → store as GHz (÷1)
    freq_divisor = 1.0

    rows = []
    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("!") or stripped.startswith('"!'):
                continue
            if stripped.startswith("#"):
                m = _OPTION_PATTERN.match(stripped)
                if m:
                    unit = m.group(1).upper()
                    scale_map = {
                        "HZ": 1e9, "KHZ": 1e6, "MHZ": 1e3, "GHZ": 1.0
                    }
                    freq_divisor = scale_map.get(unit, 1.0)
                continue
            # Data line – split on whitespace / tabs
            parts = stripped.split()
            if len(parts) < 9:
                logger.warning("Skipping short line in %s: %s", filepath.name, stripped[:60])
                continue
            try:
                vals = [float(p) for p in parts[:9]]
            except ValueError:
                logger.warning("Non-numeric data in %s: %s", filepath.name, stripped[:60])
                continue
            vals[0] /= freq_divisor   # convert to GHz
            rows.append(vals)

    df = pd.DataFrame(rows, columns=S2P_COLUMNS)
    return df


# ---------------------------------------------------------------------------
# Main merge routine
# ---------------------------------------------------------------------------
def merge_component(component_dir: Path) -> pd.DataFrame:
    """
    Merge all .s2p files in a component directory into one DataFrame.
    Adds columns: component, temperature_C, source_file.
    """
    s2p_files = sorted(component_dir.glob("*.s2p")) + sorted(component_dir.glob("*.S2p")) + sorted(component_dir.glob("*.S2P"))
    # Deduplicate (case-insensitive glob may overlap on some OS)
    seen, unique_files = set(), []
    for f in s2p_files:
        key = f.name.lower()
        if key not in seen:
            seen.add(key)
            unique_files.append(f)

    if not unique_files:
        logger.warning("No .s2p files found in %s", component_dir)
        return pd.DataFrame()

    frames = []
    for filepath in unique_files:
        logger.info("  Parsing: %s", filepath.name)
        temp = extract_temperature(filepath)
        if temp is None:
            temp = fallback_temperature_from_filename(filepath)
            logger.info("    Temperature from filename: %s °C", temp)
        else:
            logger.info("    Temperature from header:   %s °C", temp)

        df = parse_s2p(filepath)
        df.insert(0, "component", component_dir.name)
        df.insert(1, "temperature_C", temp if temp is not None else np.nan)
        df["source_file"] = filepath.name
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(["temperature_C", "Frequency_GHz"]).reset_index(drop=True)
    return merged


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Datasets directory: %s", DATASETS_DIR)

    component_dirs = [d for d in DATASETS_DIR.iterdir() if d.is_dir()]
    if not component_dirs:
        logger.error("No component sub-folders found in %s", DATASETS_DIR)
        sys.exit(1)

    all_frames = []
    for comp_dir in sorted(component_dirs):
        logger.info("Processing component: %s", comp_dir.name)
        df = merge_component(comp_dir)
        if df.empty:
            continue

        # Per-component CSV
        comp_csv = OUTPUT_DIR / f"{comp_dir.name}_merged.csv"
        df.to_csv(comp_csv, index=False)
        logger.info("  Saved: %s  (%d rows)", comp_csv.name, len(df))
        all_frames.append(df)

    if not all_frames:
        logger.error("No data was merged. Check dataset files.")
        sys.exit(1)

    composite = pd.concat(all_frames, ignore_index=True)
    composite.to_csv(COMPOSITE_FILE, index=False)
    logger.info("=" * 60)
    logger.info("Composite dataset saved: %s", COMPOSITE_FILE)
    logger.info("Total rows : %d", len(composite))
    logger.info("Components : %s", composite["component"].unique().tolist())
    logger.info("Temperatures (°C): %s", sorted(composite["temperature_C"].dropna().unique().tolist()))
    logger.info("Freq range (GHz) : %.4f – %.4f", composite["Frequency_GHz"].min(), composite["Frequency_GHz"].max())
    logger.info("=" * 60)

    # Summary statistics per component & temperature
    summary = (
        composite.groupby(["component", "temperature_C"])
        .agg(
            freq_points=("Frequency_GHz", "count"),
            freq_min_GHz=("Frequency_GHz", "min"),
            freq_max_GHz=("Frequency_GHz", "max"),
        )
        .reset_index()
    )
    summary_file = OUTPUT_DIR / "merge_summary.csv"
    summary.to_csv(summary_file, index=False)
    logger.info("Merge summary : %s", summary_file)
    print("\nMerge Summary:\n", summary.to_string(index=False))

    return composite


if __name__ == "__main__":
    run()
