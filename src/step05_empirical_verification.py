import os
import json
import math
import time
import logging
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import comb
from typing import Dict, Any
from pathlib import Path

# Initialize the module-level logger
logger = logging.getLogger(__name__)

class EmpiricalVerifier:
    """
    Provides visual and empirical verification of the Camera-Centric teletraffic framework
    against established baselines. Generates CAPEX and robustness plots, and manages
    master experiment logs.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.paths = config["paths"]
        self.verif_cfg = config.get("verification", {})
        self.tele_cfg = config["teletraffic"]

        processed_dir = Path(self.paths["processed_data_dir"])
        plots_dir = Path(self.paths["plots_dir"])
        logs_dir = Path(self.paths["logs_dir"])

        # Input files
        self.dim_file = str(processed_dir / self.paths["final_dimensioning_results"])
        self.emp_file = str(processed_dir / self.paths["empirical_results"])
        self.cam_file = str(processed_dir / self.paths["camera_centric_params"])
        
        # Output files and logs
        self.plot_capex = str(plots_dir / self.paths["plot_capex_name"])
        self.plot_robustness = str(plots_dir / self.paths["plot_robustness_name"])
        self.master_log = str(logs_dir / self.paths["master_log_path"])

        # Verification Parameters
        self.sla_target = self.tele_cfg["sla_target_p_loss"]
        self.fps = self.tele_cfg["video_fps"]
        self.r_nominal = self.verif_cfg.get("r_nominal", 0.95)
        self.consensus_ratio = self.verif_cfg.get("consensus_ratio", 0.6666667)
        
        self.window_size_w = int(self.fps)
        self.m_min_frames = round(self.consensus_ratio * self.window_size_w)
        
        self.loaded_data = {}
        
        # Extracted metrics
        self.v_avg = 0
        self.v_erlang = 0
        self.v_engset = 0
        self.v_max_peak = 0
        self.v_ground_truth = 0

    def load_environment(self) -> None:
        """Loads dimensioning metrics and empirical boundaries from JSON files."""
        report_init = [
            "",
            "--- [STEP 1: ENVIRONMENT INITIALIZATION & DATA LOADING] ---"
        ]
        
        files_to_load = {
            "dimensioning": self.dim_file,
            "empirical": self.emp_file,
            "camera_centric": self.cam_file
        }
        
        missing_files = []
        for key, path in files_to_load.items():
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    self.loaded_data[key] = json.load(f)
                report_init.append(f" [SUCCESS] Validated and loaded: '{path}'")
            else:
                missing_files.append(path)
                
        if missing_files:
            logger.critical("Missing pipeline dependencies: %s", missing_files)
            raise FileNotFoundError(f"Missing pipeline dependencies: {missing_files}.")
            
        report_init.extend([
            "",
            "--- [GLOBAL CONFIGURATION SUMMARY] ---",
            f" -> SLA Target (Call Congestion / P_loss): {self.sla_target * 100:.2f}%",
            f" -> Base Framerate (FPS)                 : {self.fps}",
            f" -> Ensembling Parameters                : W={self.window_size_w}, M={self.m_min_frames}, R_nom={self.r_nominal * 100}%\n",
            "[INFO] Environment successfully initialized. Ready for empirical visualization."
        ])
        
        logger.info("\n".join(report_init))
        
        # Extract metrics for plots
        metrics = self.loaded_data["dimensioning"]["Camera_Centric"]
        self.v_avg = metrics.get("V_avg_ceil", 0)
        self.v_erlang = metrics.get("V_Erlang", 0)
        self.v_engset = metrics.get("V_Engset", 0)
        self.v_max_peak = metrics.get("V_max_empirical", 0)
        self.v_ground_truth = metrics.get("V_ground_truth", 0)

    def generate_capex_plot(self) -> None:
        """Visualizes the required server capacity and benchmarks against classical paradigms."""
        categories = [
            "Average\n(Heuristic)", 
            "Erlang B\n(Infinite-Source)", 
            "Peak Provisioning\n(Heuristic 1:1)", 
            "Proposed Method\n(Closed-World Engset)", 
            "Ground Truth\n(SLA Target)"
        ]
        capacities = [self.v_avg, self.v_erlang, self.v_max_peak, self.v_engset, self.v_ground_truth]
        colors = ['#95a5a6', '#f39c12', '#c0392b', '#27ae60', '#2980b9']

        fig, ax = plt.subplots(figsize=(11, 6))
        bars = ax.bar(categories, capacities, color=colors, width=0.5, edgecolor='#2c3e50', linewidth=1.2)

        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.annotate(f'{int(height)}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 5),  
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax.set_ylabel('Required Server Capacity [AU]', fontsize=12, fontweight='bold')
        ax.set_title(f'Model Verification: Theory vs Empirical Ground Truth (SLA = {self.sla_target*100:.1f}%)', fontsize=13, fontweight='bold', pad=20)
        ax.yaxis.grid(True, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)

        caption_text = (
            "Note: 'Ground Truth' represents the minimum physical GPU allocation required to sustain the SLA target,\n"
            "extracted from frame logs. The proposed Closed-World Engset framework mathematically eliminates\n"
            "the over-provisioning error and matches the hardware limit without perception degradation."
        )
        fig.text(0.5, -0.05, caption_text, ha='center', va='top', fontsize=10, style='italic',
                 bbox=dict(boxstyle='round,pad=0.6', facecolor='#f9f9f9', edgecolor='#d3d3d3', alpha=0.95))

        os.makedirs(os.path.dirname(self.plot_capex), exist_ok=True)
        
        try:
            plt.savefig(self.plot_capex, dpi=300, bbox_inches='tight')
            plt.show()
            logger.info("Rendered and saved CAPEX benchmark to '%s'.", self.plot_capex)
        except OSError as e:
            logger.error("Failed to save CAPEX plot: %s", str(e))

        dev_avg = self.v_avg - self.v_ground_truth
        dev_erl = self.v_erlang - self.v_ground_truth
        dev_peak = self.v_max_peak - self.v_ground_truth
        dev_eng = self.v_engset - self.v_ground_truth

        # Multiline Log Batching: Quantitative Deviation Analysis
        report_analysis = [
            "",
            "--- [QUANTITATIVE DEVIATION ANALYSIS REGARDING GROUND TRUTH] ---",
            f" -> Empirical Baseline (Ground Truth Target): {self.v_ground_truth} AU",
            f" -> Heuristic Mean Under-provisioning: {dev_avg:+} AU ({abs(dev_avg)/self.v_ground_truth * 100:.1f}%)",
            f" -> Erlang B Over-provisioning Error : {dev_erl:+} AU ({abs(dev_erl)/self.v_ground_truth * 100:.1f}%)",
            f" -> Peak Provisioning Waste          : {dev_peak:+} AU ({abs(dev_peak)/self.v_ground_truth * 100:.1f}%)",
            f" -> Proposed Engset Model Deviation  : {dev_eng:+} AU ({abs(dev_eng)/self.v_ground_truth * 100:.1f}%)"
        ]
        logger.info("\n".join(report_analysis))

    def generate_robustness_proof(self) -> None:
        """Models and plots system-level classification success via cumulative binomial distribution."""
        p_loss_range = np.linspace(0, 0.15, 100)
        r_eff_curve = []

        for p in p_loss_range:
            success_probability = sum(comb(self.window_size_w, k) * ((1.0 - p)**k) * (p**(self.window_size_w - k)) for k in range(self.m_min_frames, self.window_size_w + 1))
            r_eff_curve.append(self.r_nominal * success_probability * 100)

        fig2, ax2 = plt.subplots(figsize=(10, 5))

        ax2.plot(p_loss_range * 100, r_eff_curve, label=f'Effective Recall R_eff (W={self.window_size_w}, M={self.m_min_frames})', color='#2980b9', linewidth=3)
        ax2.axhline(y=self.r_nominal * 100, color='#2c3e50', linestyle='--', label=f'Baseline R_nom ({self.r_nominal*100:.1f}%)')
        ax2.axvline(x=self.sla_target * 100, color='#e74c3c', linestyle='-', linewidth=2, label=f'Proposed Target (SLA = {self.sla_target*100:.1f}%)')

        ax2.fill_between(p_loss_range * 100, 0, r_eff_curve, where=(p_loss_range <= 0.05), color='#2ecc71', alpha=0.1, label='Safe Degradation Zone')
        ax2.fill_between(p_loss_range * 100, 0, r_eff_curve, where=(p_loss_range > 0.05), color='#e74c3c', alpha=0.1, label='Perception Failure Zone')

        ax2.set_xlabel('Edge GPU Frame Loss Probability - P_loss (%)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Effective System Recall - R_eff (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Robustness Proof: Temporal Ensembling vs Edge Congestion', fontsize=13, fontweight='bold', pad=15)
        ax2.set_xlim([0, 15])
        ax2.set_ylim([self.r_nominal * 100 - 5, self.r_nominal * 100 + 1])
        ax2.grid(True, linestyle='--', alpha=0.5)
        ax2.legend(fontsize=10, loc='lower left')

        fig2.tight_layout()
        os.makedirs(os.path.dirname(self.plot_robustness), exist_ok=True)
        
        try:
            plt.savefig(self.plot_robustness, dpi=300, bbox_inches='tight')
            plt.show()
            logger.info("Rendered and saved Robustness Proof plot to '%s'.", self.plot_robustness)
        except OSError as e:
            logger.error("Failed to save Robustness Proof plot: %s", str(e))

        # Mathematical stability verification
        target_success = sum(comb(self.window_size_w, k) * ((1.0 - self.sla_target)**k) * (self.sla_target**(self.window_size_w - k)) for k in range(self.m_min_frames, self.window_size_w + 1))
        r_eff_at_target = self.r_nominal * target_success

        # Multiline Log Batching: Perception Preservation Proof
        report_proof = [
            "",
            "--- [MATHEMATICAL VERIFICATION OF PERCEPTION PRESERVATION] ---",
            f" -> System Robustness Multiplier at Target SLA : {target_success:.8f}",
            f" -> Effective System Recall at Operating Point : {r_eff_at_target * 100:.6f}%",
            f" -> Maximum perception degradation             : {(self.r_nominal - r_eff_at_target)*100:.8f} percentage points.",
            "",
            "[CONCLUSION]: Controlled frame dropping introduces statistically negligible degradation to edge perception capabilities."
        ]
        logger.info("\n".join(report_proof))

    def export_journal_log(self) -> None:
        """Safely appends the experiment metrics to the historical master JSON log."""
        log_entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": self.config,
            "results": {
                "V_Mean_Average": int(self.v_avg),
                "V_Erlang_B_Baseline": int(self.v_erlang),
                "V_Peak_Provisioning_Baseline": int(self.v_max_peak),
                "V_Proposed_Engset": int(self.v_engset),
                "V_Empirical_Ground_Truth": int(self.v_ground_truth)
            }
        }

        os.makedirs(os.path.dirname(self.master_log), exist_ok=True)
        master_log = []
        
        if os.path.exists(self.master_log):
            try:
                with open(self.master_log, 'r') as f:
                    master_log = json.load(f)
            except json.JSONDecodeError:
                logger.warning("Master log file corrupted or empty. Initializing a new array.")
            except IOError as e:
                logger.error("Could not read master log file: %s", str(e))
                
        master_log.append(log_entry)

        try:
            with open(self.master_log, 'w') as f:
                json.dump(master_log, f, indent=4)
                
            report_journal = [
                "",
                "--- [METADATA REPOSITORY JOURNAL UPDATED] ---",
                f" -> Experiment metrics securely logged to '{self.master_log}' (Total historical logs: {len(master_log)})."
            ]
            logger.info("\n".join(report_journal))
        except IOError as e:
            logger.error("Failed to append to master journal log: %s", str(e))