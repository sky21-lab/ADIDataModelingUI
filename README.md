# Analog Devices RF S-Parameter Data Modeling & Prediction Engine

A complete end-to-end Machine Learning data modeling project built with Python and `scikit-learn` to ingest, train, evaluate, and query RF S-parameter datasets (magnitude in dB and phase in degrees) across continuous frequency and temperature operating points.

---

## 🚀 Key Capabilities

- **Touchstone Ingestion**: Automatically scans component folders inside `Datasets/`, parses Touchstone `.s2p` (DB/DEG format) files, extracts temperature conditions from headers, and merges them into a clean composite dataset.
- **Scikit-Learn ML Pipelines**:
  - **Feature Scaling**: `StandardScaler`
  - **Polynomial Features**: Tunable degree expansion to capture non-linear RF interactions
  - **Universal Regressor Registry**: Selectable choice of 20+ scikit-learn regressors including:
    - *Linear*: Ridge, Lasso, ElasticNet, BayesianRidge, ARDRegression, HuberRegressor, SGDRegressor, TheilSen
    - *Ensembles*: RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, AdaBoostRegressor, BaggingRegressor
    - *Kernel & Distance*: KernelRidge, SVR, KNeighborsRegressor
    - *Neural & Probabilistic*: MLPRegressor, GaussianProcessRegressor
  - **Hyperparameter Optimization**: `RandomizedSearchCV` / `GridSearchCV` with $K$-Fold cross-validation.
- **Inference & Query Engine**:
  - Query $S_{xy\text{\_Mag}}$ (dB) and $S_{xy\text{\_Phase}}$ (deg) at any arbitrary continuous `(Frequency, Temperature)`.
  - Automatic classification of operating point: **In-Range**, **Temperature/Frequency Interpolation**, or **Extrapolation**.
- **Visual Analytics**: 40+ high-resolution comparison plots per component:
  - Measured vs. Model prediction overlays
  - Residuals ($y_{\text{meas}} - y_{\text{pred}}$) vs frequency
  - Scatter actual vs. predicted with identity line
  - Continuous temperature interpolation and extrapolation sweep curves
  - 2D surface heat-maps ($f \times T \to S_{xy}$)
  - Regressor leaderboard bar charts
- **Interactive UI**: Desktop GUI built with `Tkinter` to query, visualize plots, and run operations with one click.

---

## 📁 Project Structure

```text
ADIDataModelingUI/
├── Datasets/                               # Raw RF S-parameter files per component
│   └── ADPA9005AEHZ/
│       ├── ADPA9005AEHZ_SParameters25degC.S2p
│       ├── ADPA9005AEHZ_SParameters85degC.S2p
│       └── ADPA9005AEHZ_SParametersM40degC.S2p
├── MergedData/                             # Output from Operation 1
│   ├── composite_dataset.csv               # Unified dataset with engineered features
│   ├── ADPA9005AEHZ_merged.csv             # Per-component merged CSV
│   └── merge_summary.csv                   # Range & sample count metadata
├── Models/                                 # Output from Operation 2
│   ├── ADPA9005AEHZ/                       # Serialized best-performing ML pipelines (.pkl)
│   │   ├── S11_Mag_dB__best_RandomForestRegressor.pkl
│   │   ├── S11_Phase_deg__best_RandomForestRegressor.pkl
│   │   ├── S21_Mag_dB__best_RandomForestRegressor.pkl
│   │   ├── S21_Phase_deg__best_RandomForestRegressor.pkl
│   │   ├── S12_Mag_dB__best_RandomForestRegressor.pkl
│   │   ├── S12_Phase_deg__best_RandomForestRegressor.pkl
│   │   ├── S22_Mag_dB__best_RandomForestRegressor.pkl
│   │   └── S22_Phase_deg__best_RandomForestRegressor.pkl
│   └── tuning_results.csv                  # Cross-validation leaderboard & metrics
├── Plots/                                  # Output from Operation 3
│   └── ADPA9005AEHZ/                       # 41 PNG comparison plots
├── op1_merge_datasets.py                   # Operation 1: Ingestion & Feature Engineering
├── op2_hyperparameter_tuning.py            # Operation 2: Pipeline Tuning & Model Selection
├── op3_plots_and_query.py                  # Operation 3: Plot Generation & Query API
├── query.py                                # Fast CLI query tool (with Interp/Extrap detection)
├── ui_app.py                               # Tkinter Desktop GUI
├── main.py                                 # Master Orchestrator for all 3 operations
└── requirements.txt                        # Python dependencies
```

---

## 🛠️ Installation

```powershell
pip install -r requirements.txt
```

---

## ⚙️ The Three Operations

### Operation 1: Merge Individual S-Parameter Data Files

Scans `Datasets/`, parses Touchstone `.s2p` comments to extract operating temperature, extracts frequency and $S$-parameter columns, converts frequency to standard GHz, and attaches `component` and `temperature_C` features.

```powershell
python op1_merge_datasets.py
```

**Output**:
- `MergedData/composite_dataset.csv`
- `MergedData/ADPA9005AEHZ_merged.csv`
- `MergedData/merge_summary.csv`

---

### Operation 2: Hyperparameter Tuning with Scikit Pipeline

Builds a flexible scikit-learn pipeline for each target parameter:
$$\mathbf{X} = [\text{Frequency\_GHz}, \text{temperature\_C}] \longrightarrow \text{StandardScaler} \longrightarrow \text{PolynomialFeatures} \longrightarrow \text{Regressor}$$

Tunes hyperparameters using `RandomizedSearchCV` or `GridSearchCV` with $K$-Fold cross validation and persists the best model for each of the 8 targets:
- $S_{11}$: Magnitude (`S11_Mag_dB`), Phase (`S11_Phase_deg`)
- $S_{21}$: Magnitude (`S21_Mag_dB`), Phase (`S21_Phase_deg`)
- $S_{12}$: Magnitude (`S12_Mag_dB`), Phase (`S12_Phase_deg`)
- $S_{22}$: Magnitude (`S22_Mag_dB`), Phase (`S22_Phase_deg`)

```powershell
# Tune all targets across regressors with 5-fold CV:
python op2_hyperparameter_tuning.py --search random --n_iter 30 --cv 5

# Or tune specific targets with chosen regressors:
python op2_hyperparameter_tuning.py --targets S21_Mag_dB S21_Phase_deg --regressors Ridge RandomForestRegressor HistGradientBoostingRegressor
```

---

### Operation 3: Comparison Plots & Query Engine

Compares measured data against model predictions and exports publication-quality plots:
- Measured vs. Predicted response across all temperatures
- Residual distributions
- Parity/scatter plots ($y_{\text{actual}}$ vs $y_{\text{pred}}$)
- Temperature interpolation & extrapolation sweeps
- 2D frequency-temperature response surface heatmaps
- Regressor cross-validation leaderboard

```powershell
python op3_plots_and_query.py --component ADPA9005AEHZ --query-freq 12.5 --query-temp 50.0
```

---

### Operation 4: Continuous-Time Laplace Transfer Function Fitting

Fits a continuous-time rational Laplace transfer function $H(s) = \frac{B(s)}{A(s)}$ for each $S_{xy}$ ($S_{11}, S_{21}, S_{12}, S_{22}$) from frequency, magnitude (dB), and phase (degrees):

$$H(s) = \frac{\sum_{k=0}^m b_k s_n^k}{s_n^n + \sum_{k=0}^{n-1} a_k s_n^k} \quad \text{where } s_n = \frac{s}{\omega_0} = j \frac{f}{f_{\text{norm}}}$$

- **Sanathanan-Koerner (SK) Iteration**: Iteratively weights least-squares equations by $W^{(i)} = \frac{1}{|A^{(i)}(s_n)|^2}$ for accurate rational function convergence.
- **Pole Stability Enforcement**: Reflects any unstable poles into the Left Half Plane ($\text{Re}(p) < 0$), ensuring Bounded-Input Bounded-Output (BIBO) stability.
- **Symbolic Export via SymPy**: Derives exact algebraic $H(s_n)$ transfer function representations.
- **Bode & $s$-Plane Plots**: Exports Bode magnitude/phase comparison curves and complex $s$-plane pole-zero constellation maps.

```powershell
# Fit 4th-order numerator / 5th-order denominator Laplace TF for all ports at 25°C:
python op4_laplace_transfer_function.py --component ADPA9005AEHZ --temperature 25.0 --num-order 4 --den-order 5
```

**Output**:
- Models & Summary: `Models/<component>/laplace_tf/` (`.pkl` and `.json`)
- Bode & Pole-Zero Plots: `Plots/<component>/laplace_tf/` (`.png`)

---

## 🔍 S-Parameter Query Interface

Query individual or all 4 ports at any arbitrary continuous frequency and operating temperature:

### 1. Command-Line Query (`query.py`)

```powershell
# Query S21 at 12.5 GHz and 50.0 °C (interpolated between 25°C and 85°C):
python query.py --component ADPA9005AEHZ --param S21 --freq 12.5 --temp 50.0

# Query all 4 ports (S11, S21, S12, S22) simultaneously:
python query.py --component ADPA9005AEHZ --all --freq 10.0 --temp 25.0

# Extrapolation test beyond measured temperature range:
python query.py --component ADPA9005AEHZ --param S21 --freq 55.0 --temp 100.0

# Interactive REPL prompt:
python query.py --interactive
```

### 2. Python API

```python
from op3_plots_and_query import query_model

result = query_model(
    component="ADPA9005AEHZ",
    target="S21_Mag_dB",
    frequency_ghz=14.5,
    temperature_c=45.0
)
print(f"Predicted S21: {result['predicted_value']} dB (Model: {result['regressor']})")
```

---

## 🖥️ Graphical User Interface (GUI)

Launch the desktop UI either from terminal or directly from within the Jupyter Notebook:

### Option A: From Jupyter Notebook
Run the cell in **Step 7** of `RF_DataModeling_StepByStep_Verification.ipynb`:
```python
import sys, subprocess
proc = subprocess.Popen([sys.executable, 'ui_app.py'])
print(f'UI launched with PID: {proc.pid}')
```

### Option B: From Command Line
```powershell
python ui_app.py
```

Features in the GUI:
1. **Interactive Query Tab**:
   - Set frequency and temperature.
   - Click **Query All S-Parameters (2-Port)** to view predicted magnitudes and phases.
   - Visual badges alert whether the query point is **Measured Discrete**, **Interpolated**, or **Extrapolated**.
2. **Comparison Plots Viewer Tab**:
   - Browse and preview all 41 generated comparison plots directly within the app.
3. **Pipeline Operations Tab**:
   - Execute Operations 1, 2, or 3 with live console output in the window.

---

## 🎯 Master Orchestrator (`main.py`)

Run the complete pipeline end-to-end:

```powershell
# Run full workflow (Op 1 -> Op 2 -> Op 3):
python main.py

# List all available scikit-learn regressors:
python main.py --list-regressors
```

