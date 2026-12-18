"""
ui_app.py – ADI RF Component Data Modeling & Query GUI
======================================================
Desktop GUI built with Tkinter for:
  1. Interactive Query of Sxy_Mag and Sxy_Phase at any (Frequency, Temperature).
  2. Automatic detection & display of Interpolation vs Extrapolation status.
  3. Visual Plot Viewer to inspect Measured vs Predicted comparison plots.
  4. One-click execution of Operations 1, 2, and 3.

Launch:
    python ui_app.py
"""

import sys
import os
import subprocess
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk

# Import project utilities
from op3_plots_and_query import query_model, ALL_TARGET_COLS, MODELS_DIR, PLOTS_DIR, MERGED_DIR
from query import get_component_bounds, classify_operating_point

BASE_DIR = Path(__file__).resolve().parent


class RFDataModelingUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ADI RF Component Data Modeling & S-Parameter Query UI")
        self.geometry("1100x750")
        self.minsize(900, 650)

        # Style configuration
        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except Exception:
            pass

        self.component_var = tk.StringVar(value="ADPA9005AEHZ")
        self.freq_var = tk.DoubleVar(value=10.0)
        self.temp_var = tk.DoubleVar(value=25.0)
        self.current_plot_image = None

        self._create_widgets()
        self._populate_components()
        self._update_bounds_display()

    def _create_widgets(self):
        # Top banner
        header_frame = tk.Frame(self, bg="#0A2540", height=60)
        header_frame.pack(fill=tk.X, side=tk.TOP)

        title_label = tk.Label(
            header_frame,
            text="Analog Devices – RF S-Parameter ML Modeling & Inference Engine",
            font=("Segoe UI", 14, "bold"),
            fg="#FFFFFF",
            bg="#0A2540",
            padx=15,
            pady=12,
        )
        title_label.pack(side=tk.LEFT)

        subtitle_label = tk.Label(
            header_frame,
            text="Polynomial Pipeline & Scikit-Learn Regressors",
            font=("Segoe UI", 10, "italic"),
            fg="#635BFF",
            bg="#0A2540",
            padx=15,
        )
        subtitle_label.pack(side=tk.RIGHT)

        # Main notebook (Tabs)
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.tab_query = ttk.Frame(self.notebook)
        self.tab_plots = ttk.Frame(self.notebook)
        self.tab_ops = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_query, text="  🔍 S-Parameter Query & Interpolation  ")
        self.notebook.add(self.tab_plots, text="  📈 Comparison Plots Viewer  ")
        self.notebook.add(self.tab_ops, text="  ⚙️ Pipeline Operations (1, 2, 3)  ")

        self._build_query_tab()
        self._build_plots_tab()
        self._build_ops_tab()

    # -----------------------------------------------------------------------
    # TAB 1: S-Parameter Query
    # -----------------------------------------------------------------------
    def _build_query_tab(self):
        left_frame = ttk.LabelFrame(self.tab_query, text="Query Parameters", padding=15)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        # Component selector
        ttk.Label(left_frame, text="RF Component:", font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 2))
        self.comp_combo = ttk.Combobox(left_frame, textvariable=self.component_var, state="readonly", width=25)
        self.comp_combo.pack(anchor=tk.W, pady=(0, 10))
        self.comp_combo.bind("<<ComboboxSelected>>", lambda e: self._update_bounds_display())

        # Operating range info box
        self.bounds_info_label = ttk.Label(
            left_frame,
            text="Loading bounds...",
            foreground="#555555",
            justify=tk.LEFT,
            font=("Segoe UI", 8),
        )
        self.bounds_info_label.pack(anchor=tk.W, pady=(0, 15))

        # Frequency input
        ttk.Label(left_frame, text="Frequency (GHz):", font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 2))
        freq_entry = ttk.Entry(left_frame, textvariable=self.freq_var, width=15)
        freq_entry.pack(anchor=tk.W, pady=(0, 10))

        # Temperature input
        ttk.Label(left_frame, text="Temperature (°C):", font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 2))
        temp_entry = ttk.Entry(left_frame, textvariable=self.temp_var, width=15)
        temp_entry.pack(anchor=tk.W, pady=(0, 15))

        # Query buttons
        btn_query_all = tk.Button(
            left_frame,
            text="Query All S-Parameters (2-Port)",
            bg="#635BFF",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=6,
            command=self._on_query_all,
            cursor="hand2",
        )
        btn_query_all.pack(fill=tk.X, pady=(0, 8))

        # Status badge
        self.status_badge = tk.Label(
            left_frame,
            text="Ready",
            bg="#E2E8F0",
            fg="#334155",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=4,
            relief=tk.GROOVE,
            wraplength=220,
        )
        self.status_badge.pack(fill=tk.X, pady=(15, 0))

        # Right frame: Results table
        right_frame = ttk.LabelFrame(self.tab_query, text="Predicted S-Parameters & Model Metadata", padding=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        cols = ("Parameter", "Magnitude (dB)", "Phase (deg)", "Selected Model", "CV R²")
        self.results_tree = ttk.Treeview(right_frame, columns=cols, show="headings", height=10)
        for c in cols:
            self.results_tree.heading(c, text=c)
            self.results_tree.column(c, anchor=tk.CENTER, width=120)
        self.results_tree.column("Selected Model", width=180)

        tree_scroll = ttk.Scrollbar(right_frame, orient=tk.VERTICAL, command=self.results_tree.yview)
        self.results_tree.configure(yscrollcommand=tree_scroll.set)

        self.results_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def _populate_components(self):
        datasets_dir = BASE_DIR / "Datasets"
        comps = []
        if datasets_dir.exists():
            comps = [d.name for d in datasets_dir.iterdir() if d.is_dir()]
        if not comps:
            comps = ["ADPA9005AEHZ"]
        self.comp_combo["values"] = comps
        if comps:
            self.comp_combo.current(0)

    def _update_bounds_display(self):
        comp = self.component_var.get()
        b = get_component_bounds(comp)
        txt = (
            f"Measured Bounds:\n"
            f"• Freq: {b['freq_min']:.2f} – {b['freq_max']:.2f} GHz\n"
            f"• Temp: {b['temps']} °C"
        )
        self.bounds_info_label.config(text=txt)

    def _on_query_all(self):
        comp = self.component_var.get()
        try:
            freq = float(self.freq_var.get())
            temp = float(self.temp_var.get())
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter valid numeric values for Frequency and Temperature.")
            return

        bounds = get_component_bounds(comp)
        status_text = classify_operating_point(freq, temp, bounds)

        # Style status badge
        if "Extrapolation" in status_text:
            self.status_badge.config(text=f"⚠️ {status_text}", bg="#FEE2E2", fg="#991B1B")
        elif "Interpolation" in status_text:
            self.status_badge.config(text=f"ℹ️ {status_text}", bg="#FEF3C7", fg="#92400E")
        else:
            self.status_badge.config(text=f"✅ {status_text}", bg="#D1FAE5", fg="#065F46")

        # Clear tree
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)

        ports = ["S11", "S21", "S12", "S22"]
        for p in ports:
            mag_col = f"{p}_Mag_dB"
            phase_col = f"{p}_Phase_deg"

            mag_val_str = "N/A"
            phase_val_str = "N/A"
            model_name = "N/A"
            r2_str = "N/A"

            try:
                r_mag = query_model(comp, mag_col, freq, temp)
                mag_val_str = f"{r_mag['predicted_value']:.4f} dB"
                model_name = r_mag['regressor']
                r2_str = f"{r_mag['cv_r2']:.4f}" if r_mag['cv_r2'] is not None else "N/A"
            except Exception:
                mag_val_str = "Not trained"

            try:
                r_phase = query_model(comp, phase_col, freq, temp)
                phase_val_str = f"{r_phase['predicted_value']:.4f}°"
                if model_name == "N/A":
                    model_name = r_phase['regressor']
                    r2_str = f"{r_phase['cv_r2']:.4f}" if r_phase['cv_r2'] is not None else "N/A"
            except Exception:
                phase_val_str = "Not trained"

            self.results_tree.insert("", tk.END, values=(p, mag_val_str, phase_val_str, model_name, r2_str))

    # -----------------------------------------------------------------------
    # TAB 2: Comparison Plots Viewer
    # -----------------------------------------------------------------------
    def _build_plots_tab(self):
        top_ctrl = ttk.Frame(self.tab_plots, padding=10)
        top_ctrl.pack(fill=tk.X)

        ttk.Label(top_ctrl, text="Select Plot:", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(0, 10))
        self.plot_combo = ttk.Combobox(top_ctrl, state="readonly", width=55)
        self.plot_combo.pack(side=tk.LEFT, padx=(0, 10))
        self.plot_combo.bind("<<ComboboxSelected>>", lambda e: self._display_selected_plot())

        btn_refresh = ttk.Button(top_ctrl, text="🔄 Refresh Plots List", command=self._refresh_plots_list)
        btn_refresh.pack(side=tk.LEFT)

        # Image display container
        self.canvas_frame = ttk.Frame(self.tab_plots, padding=5)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True)

        self.plot_label = tk.Label(self.canvas_frame, text="Select a plot from the dropdown above to view.", bg="#F8FAFC")
        self.plot_label.pack(fill=tk.BOTH, expand=True)

        self._refresh_plots_list()

    def _refresh_plots_list(self):
        comp = self.component_var.get()
        comp_plots_dir = PLOTS_DIR / comp
        laplace_plots_dir = comp_plots_dir / "laplace_tf"
        all_pngs = []
        if comp_plots_dir.exists():
            all_pngs += [p.name for p in comp_plots_dir.glob("*.png")]
        if laplace_plots_dir.exists():
            all_pngs += [f"laplace_tf/{p.name}" for p in laplace_plots_dir.glob("*.png")]

        all_pngs = sorted(all_pngs)
        self.plot_combo["values"] = all_pngs
        if all_pngs:
            self.plot_combo.current(0)
            self._display_selected_plot()
        else:
            self.plot_combo["values"] = []
            self.plot_label.config(text=f"No plots generated yet in Plots/{comp}/. Run Operation 3 or 4 to generate.", image="")

    def _display_selected_plot(self):
        comp = self.component_var.get()
        plot_name = self.plot_combo.get()
        if not plot_name:
            return
        plot_path = PLOTS_DIR / comp / plot_name
        if not plot_path.exists():
            return

        try:
            pil_img = Image.open(plot_path)
            # Resize image to fit nicely within window while preserving aspect ratio
            max_w, max_h = 950, 520
            pil_img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
            self.current_plot_image = ImageTk.PhotoImage(pil_img)
            self.plot_label.config(image=self.current_plot_image, text="")
        except Exception as err:
            self.plot_label.config(text=f"Error loading image: {err}", image="")

    # -----------------------------------------------------------------------
    # TAB 3: Operations Runner
    # -----------------------------------------------------------------------
    def _build_ops_tab(self):
        frame = ttk.Frame(self.tab_ops, padding=20)
        frame.pack(fill=tk.BOTH, expand=True)

        desc = (
            "Run any data modeling operation directly. Outputs and logs are updated in real time:\n\n"
            "• Operation 1: Parses .s2p Touchstone files, adds temperature & component features, and creates composite dataset.\n"
            "• Operation 2: Executes hyperparameter tuning across scikit-learn regressors using scaling and polynomial pipelines.\n"
            "• Operation 3: Generates comprehensive measured vs predicted comparison curves, residual plots, and heatmaps.\n"
            "• Operation 4: Fits continuous-time Laplace rational transfer functions H(s) = B(s)/A(s) with pole-zero maps."
        )
        ttk.Label(frame, text=desc, justify=tk.LEFT, wraplength=850, font=("Segoe UI", 9)).pack(anchor=tk.W, pady=(0, 20))

        btn_box = ttk.Frame(frame)
        btn_box.pack(fill=tk.X, pady=(0, 15))

        btn_op1 = tk.Button(
            btn_box, text="Run Op 1 (Merge Datasets)", bg="#0284C7", fg="white",
            font=("Segoe UI", 9, "bold"), padx=10, pady=8, relief=tk.FLAT, cursor="hand2",
            command=lambda: self._run_command_in_thread(["python", "op1_merge_datasets.py"])
        )
        btn_op1.pack(side=tk.LEFT, padx=(0, 8))

        btn_op2 = tk.Button(
            btn_box, text="Run Op 2 (Hyperparameter Tuning)", bg="#4F46E5", fg="white",
            font=("Segoe UI", 9, "bold"), padx=10, pady=8, relief=tk.FLAT, cursor="hand2",
            command=lambda: self._run_command_in_thread(["python", "op2_hyperparameter_tuning.py", "--search", "random", "--n_iter", "10", "--cv", "3"])
        )
        btn_op2.pack(side=tk.LEFT, padx=(0, 8))

        btn_op3 = tk.Button(
            btn_box, text="Run Op 3 (Generate Plots)", bg="#059669", fg="white",
            font=("Segoe UI", 9, "bold"), padx=10, pady=8, relief=tk.FLAT, cursor="hand2",
            command=lambda: self._run_command_in_thread(["python", "op3_plots_and_query.py"])
        )
        btn_op3.pack(side=tk.LEFT, padx=(0, 8))

        btn_op4 = tk.Button(
            btn_box, text="Run Op 4 (Laplace TF Fitting)", bg="#D97706", fg="white",
            font=("Segoe UI", 9, "bold"), padx=10, pady=8, relief=tk.FLAT, cursor="hand2",
            command=lambda: self._run_command_in_thread(["python", "op4_laplace_transfer_function.py", "--temperature", "25.0", "--num-order", "4", "--den-order", "5"])
        )
        btn_op4.pack(side=tk.LEFT, padx=(0, 8))

        # Log console
        ttk.Label(frame, text="Execution Console Output:", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(10, 4))
        self.log_text = tk.Text(frame, bg="#1E293B", fg="#F8FAFC", font=("Consolas", 9), height=18)
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def _run_command_in_thread(self, cmd):
        import threading
        def worker():
            self.log_text.insert(tk.END, f"\n>>> Running: {' '.join(cmd)}\n")
            self.log_text.see(tk.END)
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(BASE_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                for line in proc.stdout:
                    self.log_text.insert(tk.END, line)
                    self.log_text.see(tk.END)
                proc.wait()
                self.log_text.insert(tk.END, f">>> Finished with exit code {proc.returncode}\n")
                self.log_text.see(tk.END)
                self._refresh_plots_list()
            except Exception as e:
                self.log_text.insert(tk.END, f"Execution failed: {e}\n")
                self.log_text.see(tk.END)

        t = threading.Thread(target=worker, daemon=True)
        t.start()


def main():
    app = RFDataModelingUI()
    app.mainloop()


if __name__ == "__main__":
    main()

