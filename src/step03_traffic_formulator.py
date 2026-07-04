import json
import os
import csv
import logging
from typing import Dict, List, Any
from pathlib import Path

# Initialize the module-level logger
logger = logging.getLogger(__name__)

class TrafficClassFormulator:
    """
    Transforms dimensionless spatial Markovian parameters into rigorous
    traffic class inputs (CSV matrix) for the Kaufman-Roberts multi-rate solver.
    Aligns strictly with the Camera-Centric architecture (N=1).
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initializes the formulator with configuration paths.

        Args:
            config (Dict[str, Any]): Central configuration dictionary.
        """
        processed_dir = Path(config["paths"]["processed_data_dir"])
        self.input_file = str(processed_dir / config["paths"]["camera_centric_params"])
        self.output_csv = str(processed_dir / config["paths"]["network_config_csv"])

        self.pipeline_data: Dict[str, Any] = {}
        self.traffic_classes: List[Dict[str, Any]] = []

        # Standard headers strictly required by the subsequent analytical solvers
        self.csv_headers: List[str] = [
            "class_id", "class_type", "source_count", "requested_au", 
            "mu_n", "traffic_ratio", "lambda_all", "gamma_single", "an", 
            "", "comparison_class"
        ]

    def load_and_validate_data(self) -> None:
        """
        Loads the Markovian logs and rigorously validates the dataset 
        against globally defined metadata.
        """
        report_intro = [
            "",
            "--- [PRE-PROCESSING & DATA EXPORT ENGINE] ---",
            "Initializing environment and loading Markovian parameters..."
        ]
        logger.info("\n".join(report_intro))

        if not os.path.exists(self.input_file):
            logger.critical("Input configuration file not found: %s", self.input_file)
            raise FileNotFoundError(
                f"Input file not found: {self.input_file}. "
                "Ensure the Data Cruncher (Markov State Extractor) executed successfully."
            )

        with open(self.input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        self.pipeline_data = {
            "metadata": data["metadata"],
            "raw_data": data["traffic_params"]
        }
        
        total_cameras = len(data["traffic_params"])
        zones = data["metadata"].get("K_ZONES", 0)
        fps = data["metadata"].get("VIDEO_FPS", 30.0)
        sla = data["metadata"].get("SLA_TARGET_PLOSS", 0.01)
        
        report_success = [
            "",
            "--- [CAMERA-CENTRIC DATASET LOADED] ---",
            " -> Architecture: Camera-Centric (Bypassing independent pedestrian profiling)",
            f" -> Extracted {total_cameras} physical zones (Cameras) ready for mathematical evaluation.",
            f" -> Global variables: Zones (K_ZONES)={zones}, SLA_Target={sla * 100}%, Base_FPS={fps}"
        ]
        logger.info("\n".join(report_success))

        # Robust input validation replacing assertions
        if zones <= 0:
            logger.critical("Invalid topology configuration: No spatial zones defined.")
            raise ValueError("No spatial zones defined in the dataset.")
        if fps <= 0:
            logger.critical("Invalid temporal parameter: FPS must be greater than zero.")
            raise ValueError("Invalid FPS parameter detected.")

    def formulate_classes(self) -> None:
        """
        Autonomously converts each physical Operational-Zone into a distinct Engset 
        traffic class with a fixed source population of N=1, normalizing parameters.
        """
        report_mapping = [
            "",
            "--- [STEP 2: CAMERA-CENTRIC TRAFFIC CLASS MAPPING] ---",
            " -> Hardware Paradigm Detected: Camera-Centric.",
            " -> Each physical Operational-Zone (Camera) is mapped to an autonomous traffic class (N=1).",
            ""
        ]

        raw_data = self.pipeline_data["raw_data"]
        fps = self.pipeline_data["metadata"]["VIDEO_FPS"]
        class_counter = 1

        for z_name, params in raw_data.items():
            z_stats = params["zones"][z_name]
            
            # Convert discrete frame quanta to real seconds
            gamma_sec = z_stats["gamma_single"] * fps
            mu_sec = z_stats["mikro_n"] * fps
            
            # Camera-Centric Model: Zone acts as a SINGLE dedicated source (N=1)
            n_c = 1
            lambda_all = gamma_sec * n_c
            an_mean = lambda_all / mu_sec if mu_sec > 0 else 0.0
            
            report_mapping.append(f"   -> Class {class_counter:02d} [Node: {z_name:10s}]: AU Cost={z_stats['au_cost']}, N={n_c}, gamma={gamma_sec:.5f}, mu={mu_sec:.5f}, A_n={an_mean:.4f}")
            
            self.traffic_classes.append({
                "class_id": class_counter, 
                "class_type": "Engset",
                "source_count": n_c, 
                "requested_au": int(z_stats["au_cost"]),
                "mu_n": round(mu_sec, 6), 
                "traffic_ratio": 0.0, 
                "lambda_all": round(lambda_all, 6),
                "gamma_single": round(gamma_sec, 6), 
                "an": round(an_mean, 6),
                "": "",                                              
                "comparison_class": "Erlang" 
            })
            class_counter += 1

        self._normalize_traffic_ratios()
        
        # Batch log the entire class mapping output
        logger.info("\n".join(report_mapping))

    def _normalize_traffic_ratios(self) -> None:
        """
        Normalizes the traffic ratios across all generated classes to ensure
        mathematical stability during the Kaufman-Roberts recursion.
        """
        if not self.traffic_classes:
            return

        antn_list = [tc["an"] * tc["requested_au"] for tc in self.traffic_classes]
        sum_antn = sum(antn_list)
        
        if sum_antn > 0:
            antn_norm = [val / sum_antn for val in antn_list]
            # Security fallback: normalize against the minimum non-zero value
            positive_norms = [val for val in antn_norm if val > 0]
            min_norm = min(positive_norms) if positive_norms else 1.0
            
            for i, tc in enumerate(self.traffic_classes):
                tc["traffic_ratio"] = round(antn_norm[i] / min_norm, 6)

    def export_matrix(self) -> None:
        """Exports the formulated traffic classes to a CSV matrix."""
        try:
            with open(self.output_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.csv_headers)
                writer.writeheader()
                writer.writerows(self.traffic_classes)
                
            logger.info("Configuration matrix successfully exported to: '%s' (Total Classes: %d).", self.output_csv, len(self.traffic_classes))
        except IOError as e:
            logger.error("Failed to write traffic class matrix to CSV: %s", str(e))
            raise

    def run(self) -> None:
        """Executes the complete formulation pipeline."""
        self.load_and_validate_data()
        self.formulate_classes()
        self.export_matrix()