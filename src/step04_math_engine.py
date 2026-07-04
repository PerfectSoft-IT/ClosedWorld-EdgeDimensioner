import os
import json
import csv
import math
import copy
import logging
from typing import Dict, List, Tuple, Any
from pathlib import Path

# Initialize the module-level logger
logger = logging.getLogger(__name__)

class TeletrafficMathEngine:
    """
    Executes the multi-rate Kaufman-Roberts recursion for edge teletraffic dimensioning.
    Evaluates exact Frame Loss (Call Congestion) and Time Congestion to resolve 
    the inverse dimensioning problem for localized resources.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initializes the Math Engine with configuration paths and SLA targets.
        """
        processed_dir = Path(config["paths"]["processed_data_dir"])
        self.config_csv = str(processed_dir / config["paths"]["network_config_csv"])
        self.empirical_file = str(processed_dir / config["paths"]["empirical_results"])
        self.final_export_file = str(processed_dir / config["paths"]["final_dimensioning_results"])
        
        self.sla_target: float = config["teletraffic"]["sla_target_p_loss"]
        
        self.loaded_variants: Dict[str, List[Dict[str, Any]]] = {}
        self.empirical_data: Dict[str, Any] = {}
        self.final_results: Dict[str, Any] = {}
        self.final_export: Dict[str, Any] = {}

    def load_data(self) -> None:
        """Loads formulated traffic classes (CSV) and empirical baselines (JSON)."""
        if os.path.exists(self.empirical_file):
            with open(self.empirical_file, "r", encoding="utf-8") as f:
                self.empirical_data = json.load(f)

        if not os.path.exists(self.config_csv):
            logger.critical("Network configuration matrix not found: %s", self.config_csv)
            raise FileNotFoundError(f"Missing essential formulation file: {self.config_csv}")

        classes: List[Dict[str, Any]] = []
        with open(self.config_csv, mode='r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                classes.append({
                    "class_id": int(row["class_id"]),
                    "class_type": row["class_type"],
                    "source_count": int(row["source_count"]),
                    "requested_au": int(row["requested_au"]),
                    "mu_n": float(row["mu_n"]),
                    "traffic_ratio": float(row["traffic_ratio"]) if row.get("traffic_ratio") else 0.0,
                    "lambda_all": float(row["lambda_all"]) if row.get("lambda_all") and row["lambda_all"] != 'None' else None,
                    "gamma_single": float(row["gamma_single"]) if row.get("gamma_single") and row["gamma_single"] != 'None' else None,
                    "an": float(row["an"]) if row.get("an") and row["an"] != 'None' else None
                })
        self.loaded_variants["Camera_Centric"] = classes
        logger.info("Mathematical environment loaded successfully. Traffic classes instantiated.")

    def validate_mathematical_parameters(self) -> None:
        """Sanity check and parameter reconstruction for Engset/Erlang definitions."""
        for variant_name, class_list in self.loaded_variants.items():
            for k in class_list:
                c_type = k["class_type"].lower()
                if c_type == "erlang":
                    k["source_count"] = 0
                    k["gamma_single"] = 0.0
                    if k.get("an") is not None and k["an"] > 0:
                        if k.get("lambda_all") is None or k["lambda_all"] == 0:
                            k["lambda_all"] = k["an"] * k["mu_n"]
                    elif k.get("lambda_all") is not None and k["lambda_all"] > 0:
                        k["an"] = k["lambda_all"] / k["mu_n"]
                    else:
                        k["an"] = 0.0
                        k["lambda_all"] = 0.0
                elif c_type in ["engset", "pascal"]:
                    n_src = k["source_count"]
                    if k.get("gamma_single") is not None and k.get("lambda_all") is None:
                        k["lambda_all"] = n_src * k["gamma_single"]
                    elif k.get("lambda_all") is not None and k.get("gamma_single") is None:
                        k["gamma_single"] = k["lambda_all"] / n_src if n_src > 0 else 0.0
                    
                    if k.get("lambda_all") is not None and k.get("mu_n") is not None and k["mu_n"] > 0:
                        k["an"] = k["lambda_all"] / k["mu_n"]
                    else:
                        k["an"] = 0.0

    def calculate_time_congestion(self, traffic_classes: List[Dict[str, Any]], capacity_v: int) -> Tuple[List[float], int]:
        """Calculates Time Congestion (Blocking Probability) using Kaufman-Roberts recursion."""
        class_count = len(traffic_classes)
        n_jl = [[0.0] * (capacity_v + 1) for _ in range(class_count)]
        n_jl_plus1 = [[0.0] * (capacity_v + 1) for _ in range(class_count)]
        P = [0.0] * (capacity_v + 1)
        SCALING_THRESHOLD = 1e100
        
        is_converged = False
        iteration_step = 0

        while not is_converged:
            P[0] = 1.0
            for n in range(1, capacity_v + 1):
                kaufman_sum = 0.0
                for i, t_class in enumerate(traffic_classes):
                    t = t_class["requested_au"]
                    c_type = t_class["class_type"].lower()
                    
                    if n - t >= 0:
                        # Evaluate state-dependent arrival multipliers
                        sigma_jl_minus_tc = 1.0 
                        if c_type == "engset":
                            sigma_jl_minus_tc = (t_class["source_count"] - n_jl[i][n - t]) / t_class["source_count"]
                        elif c_type == "pascal":
                            sigma_jl_minus_tc = (t_class["source_count"] + n_jl[i][n - t]) / t_class["source_count"]
                        
                        traffic = t_class["an"] if c_type == "erlang" and t_class.get("an", 0) > 0 else (
                            t_class["lambda_all"] / t_class["mu_n"] if c_type == "erlang" else 
                            t_class["source_count"] * (t_class["gamma_single"] / t_class["mu_n"])
                        )
                        kaufman_sum += traffic * sigma_jl_minus_tc * t * P[n - t]
                
                P[n] = kaufman_sum / n
                # Prevent floating-point overflow
                if P[n] > SCALING_THRESHOLD:
                    for k in range(n + 1):
                        P[k] /= SCALING_THRESHOLD

            normalization_sum = sum(P)
            for n in range(capacity_v + 1):
                P[n] /= normalization_sum

            iteration_step += 1

            for i, t_class in enumerate(traffic_classes):
                t = t_class["requested_au"]
                c_type = t_class["class_type"].lower()
                for j in range(capacity_v + 1):
                    if j - t >= 0:
                        sigma_jl = 1.0
                        if c_type == "engset":
                            sigma_jl = (t_class["source_count"] - n_jl_plus1[i][j - t]) / t_class["source_count"]
                        elif c_type == "pascal":
                            sigma_jl = (t_class["source_count"] + n_jl_plus1[i][j - t]) / t_class["source_count"]
                        
                        ac = t_class["an"] if c_type == "erlang" and t_class.get("an", 0) > 0 else (
                            t_class["lambda_all"] / t_class["mu_n"] if c_type == "erlang" else 
                            t_class["source_count"] * (t_class["gamma_single"] / t_class["mu_n"]) * sigma_jl
                        )

                        n_jl_plus1[i][j] = (ac * P[j - t]) / P[j] if P[j] != 0 else 0.0
                        if c_type == "engset" and n_jl_plus1[i][j] > t_class["source_count"]:
                            n_jl_plus1[i][j] = t_class["source_count"]
                    else:
                        n_jl_plus1[i][j] = 0.0

            diff_sum = 0.0
            for i in range(class_count):
                for j in range(capacity_v + 1):
                    if n_jl_plus1[i][j] != 0:
                        diff_sum += abs((n_jl_plus1[i][j] - n_jl[i][j]) / n_jl_plus1[i][j])
                    n_jl[i][j] = n_jl_plus1[i][j]

            # Enforce mathematical convergence constraints
            if diff_sum <= (1e-10 * capacity_v) or iteration_step > 100:
                is_converged = True

        blocking_results = []
        for i, t_class in enumerate(traffic_classes):
            t = t_class["requested_au"]
            class_blocking_prob = sum(P[n] for n in range(capacity_v - t + 1, capacity_v + 1) if n >= 0)
            blocking_results.append(class_blocking_prob)

        return blocking_results, iteration_step

    def calculate_call_congestion(self, traffic_classes: List[Dict[str, Any]], capacity_v: int) -> Tuple[List[float], int]:
        """Calculates Call Congestion (Frame Loss) evaluated exclusively over active blocking boundaries."""
        class_count = len(traffic_classes)
        n_jl = [[0.0] * (capacity_v + 1) for _ in range(class_count)]
        n_jl_plus1 = [[0.0] * (capacity_v + 1) for _ in range(class_count)]
        P = [0.0] * (capacity_v + 1)
        SCALING_THRESHOLD = 1e100
        
        is_converged = False
        iteration_step = 0

        while not is_converged:
            P[0] = 1.0
            for n in range(1, capacity_v + 1):
                kaufman_sum = 0.0
                for i, t_class in enumerate(traffic_classes):
                    t = t_class["requested_au"]
                    c_type = t_class["class_type"].lower()
                    
                    if n - t >= 0:
                        sigma_jl_minus_tc = 1.0 
                        if c_type == "engset":
                            sigma_jl_minus_tc = (t_class["source_count"] - n_jl[i][n - t]) / t_class["source_count"]
                        elif c_type == "pascal":
                            sigma_jl_minus_tc = (t_class["source_count"] + n_jl[i][n - t]) / t_class["source_count"]
                        
                        traffic = t_class["an"] if c_type == "erlang" and t_class.get("an", 0) > 0 else (
                            t_class["lambda_all"] / t_class["mu_n"] if c_type == "erlang" else 
                            t_class["source_count"] * (t_class["gamma_single"] / t_class["mu_n"])
                        )
                        kaufman_sum += traffic * sigma_jl_minus_tc * t * P[n - t]
                
                P[n] = kaufman_sum / n
                if P[n] > SCALING_THRESHOLD:
                    for k in range(n + 1):
                        P[k] /= SCALING_THRESHOLD

            normalization_sum = sum(P)
            for n in range(capacity_v + 1):
                P[n] /= normalization_sum

            iteration_step += 1

            for i, t_class in enumerate(traffic_classes):
                t = t_class["requested_au"]
                c_type = t_class["class_type"].lower()
                for j in range(capacity_v + 1):
                    if j - t >= 0:
                        sigma_jl = 1.0
                        if c_type == "engset":
                            sigma_jl = (t_class["source_count"] - n_jl_plus1[i][j - t]) / t_class["source_count"]
                        elif c_type == "pascal":
                            sigma_jl = (t_class["source_count"] + n_jl_plus1[i][j - t]) / t_class["source_count"]
                        
                        ac = t_class["an"] if c_type == "erlang" and t_class.get("an", 0) > 0 else (
                            t_class["lambda_all"] / t_class["mu_n"] if c_type == "erlang" else 
                            t_class["source_count"] * (t_class["gamma_single"] / t_class["mu_n"]) * sigma_jl
                        )

                        n_jl_plus1[i][j] = (ac * P[j - t]) / P[j] if P[j] != 0 else 0.0
                        if c_type == "engset" and n_jl_plus1[i][j] > t_class["source_count"]:
                            n_jl_plus1[i][j] = t_class["source_count"]
                    else:
                        n_jl_plus1[i][j] = 0.0

            diff_sum = 0.0
            for i in range(class_count):
                for j in range(capacity_v + 1):
                    if n_jl_plus1[i][j] != 0:
                        diff_sum += abs((n_jl_plus1[i][j] - n_jl[i][j]) / n_jl_plus1[i][j])
                    n_jl[i][j] = n_jl_plus1[i][j]

            if diff_sum <= (1e-10 * capacity_v) or iteration_step > 100:
                is_converged = True

        loss_results = []
        for i, t_class in enumerate(traffic_classes):
            t = t_class["requested_au"]
            c_type = t_class["class_type"].lower()
            total_lambda = 0.0
            rejected_lambda = 0.0
            
            for n in range(capacity_v + 1):
                if c_type == "engset":
                    idle_sources = max(0.0, t_class["source_count"] - n_jl[i][n])
                    state_intensity = t_class["gamma_single"] * idle_sources
                elif c_type == "pascal":
                    state_intensity = t_class["gamma_single"] * (t_class["source_count"] + n_jl[i][n])
                else: 
                    state_intensity = t_class.get("lambda_all") or (t_class["an"] * t_class["mu_n"])
                    
                arrival_in_state = state_intensity * P[n]
                total_lambda += arrival_in_state
                if n > capacity_v - t:
                    rejected_lambda += arrival_in_state
                    
            p_loss = (rejected_lambda / total_lambda) if total_lambda > 0 else 0.0
            loss_results.append(p_loss)

        return loss_results, iteration_step

    def run_inverse_dimensioning(self) -> None:
        """Solves the inverse dimensioning problem using binary search to meet SLA targets."""
        MAX_SEARCH_LIMIT = 10000  # Safe upper bound for algorithmic convergence
        
        logger.info("--- [STEP 1: HARDWARE CAPACITY DIMENSIONING (ENGSET / K-R)] ---")
        
        for variant_name, class_list in self.loaded_variants.items():
            logger.info("==================== %s ====================", variant_name.upper())
            min_possible_v = max(k["requested_au"] for k in class_list)
            solution_found = False
            highest_target_loss = 0.0
            final_losses, final_blocks = [], []
            
            v_low, v_high = min_possible_v, min_possible_v
            
            logger.info("[START] Initiating heuristic optimization search. Lower bound: V = %d AU", min_possible_v)
            
            # Phase 1: Exponential Search Boundary Identification
            while True:
                losses, _ = self.calculate_call_congestion(class_list, v_high)
                highest_loss = max(losses)
                logger.info("   [PHASE 1] Exponential step V = %4d AU | Max P_loss: %7.4f%%", v_high, highest_loss * 100)
                
                if highest_loss <= self.sla_target:
                    break
                v_low = v_high
                v_high = v_high * 2 if v_high * 2 <= MAX_SEARCH_LIMIT else MAX_SEARCH_LIMIT
                if v_high == MAX_SEARCH_LIMIT:
                    break

            logger.info("   [PHASE 2] Binary bisection search within identified interval [%d, %d] AU...", v_low, v_high)
            
            # Phase 2: Binary Search Resolution
            v_test = v_high 
            while v_low <= v_high:
                v_mid = (v_low + v_high) // 2
                blocks, _ = self.calculate_time_congestion(class_list, v_mid)
                losses, _ = self.calculate_call_congestion(class_list, v_mid)
                highest_loss = max(losses)
                highest_block = max(blocks)
                
                if v_mid % 5 == 0 or v_low > v_high - 2:
                    logger.info("      ... evaluating V = %4d AU | P_loss: %7.4f%% | P_block: %7.4f%%", v_mid, highest_loss * 100, highest_block * 100)
                
                if highest_loss <= self.sla_target:
                    solution_found = True
                    v_test = v_mid
                    highest_target_loss = highest_loss
                    final_losses, final_blocks = losses, blocks
                    v_high = v_mid - 1 
                else:
                    v_low = v_mid + 1
            
            v_empirical = self.empirical_data.get("Camera_Centric", {}).get("v_actual_needed_for_sla")

            if solution_found:
                self.final_results[variant_name] = {
                    "V_optimal": v_test,
                    "Max_P_loss": highest_target_loss * 100
                }
                
                # Multiline Log Batching: Convergence Report
                report_success = [
                    "",
                    f" [SUCCESS] Convergence achieved for architecture variant: {variant_name}.",
                    f" -> THEORETICAL CAPACITY REQUIRED (V) : {v_test} AU"
                ]
                
                if v_empirical is not None:
                    report_success.append(f" -> EMPIRICAL CAPACITY REQUIRED (V)   : {v_empirical} AU")
                    difference = v_test - v_empirical
                    report_success.append(f"    [THEORETICAL ERROR MARGIN]        : {difference} AU")
                
                report_success.extend([
                    "",
                    " [METRICS DISTRIBUTION AT OPTIMAL OPERATING POINT]:"
                ])
                
                for i, (p_loss, p_block) in enumerate(zip(final_losses, final_blocks)):
                    c_type = class_list[i]['class_type']
                    au = class_list[i]['requested_au']
                    sla_status = "SAFE BOUNDARY" if p_loss < self.sla_target and p_loss != highest_target_loss else "CRITICAL CLASS (SLA DRIVER)"
                    report_success.append(f"    -> Class {class_list[i]['class_id']:02d} ({c_type:7s}, {au:2d} AU) | P_loss: {p_loss * 100:7.4f}% | P_block: {p_block * 100:7.4f}% | [{sla_status}]")
                
                logger.info("\n".join(report_success))
            else:
                logger.error("Search loop limit exceeded for variant %s without meeting SLA targets.", variant_name)

    def evaluate_baselines_and_export(self) -> None:
        """Benchmarks against classical models (Peak, Mean, Erlang) and exports JSON."""
        MAX_SEARCH_LIMIT = 10000
        
        for variant_name, class_list in self.loaded_variants.items():
            v_avg_float = 0.0
            erlang_classes = copy.deepcopy(class_list)
            
            for i, k in enumerate(class_list):
                c_type = k["class_type"].lower()
                n_sources = k["source_count"]
                
                if c_type == "engset" and n_sources > 0:
                    alpha_single = k["gamma_single"] / k["mu_n"]
                    a_real = n_sources * (alpha_single / (1.0 + alpha_single))
                else:
                    a_real = (k["lambda_all"] / k["mu_n"]) if k.get("lambda_all") and k.get("mu_n") else k["an"]
                        
                v_avg_float += (a_real * k["requested_au"])
                
                erlang_classes[i]["class_type"] = "Erlang"
                erlang_classes[i]["source_count"] = 0
                erlang_classes[i]["an"] = a_real 

            v_avg = math.ceil(v_avg_float)
            v_max_empirical = self.empirical_data.get("Camera_Centric", {}).get("global_v_max", "NO DATA")
            v_ground_truth = self.empirical_data.get("Camera_Centric", {}).get("v_actual_needed_for_sla", v_max_empirical)
            
            v_test_erlang = max(k["requested_au"] for k in erlang_classes)
            v_erlang_opt = None
            
            while v_test_erlang < MAX_SEARCH_LIMIT:
                losses_erlang, _ = self.calculate_call_congestion(erlang_classes, v_test_erlang)
                if max(losses_erlang) <= self.sla_target:
                    v_erlang_opt = v_test_erlang
                    break
                v_test_erlang += 1
            
            v_engset_opt = self.final_results.get(variant_name, {}).get("V_optimal", "ERROR")
            
            # Multiline Log Batching: Baseline Evaluation
            report_baselines = [
                "",
                "--- [STEP 2: BASELINES EVALUATION & NETWORK DIMENSIONING EXPORT] ---",
                f"==================== {variant_name.upper()} ====================",
                f" -> [AVERAGE] Average Allocation (Heuristic Mean)                  : {v_avg_float:.2f} AU (~{v_avg} AU)",
                f" -> [ERLANG B] Infinite-Source Model (Telecommunications Baseline) : {v_erlang_opt} AU",
                f" -> [PEAK] Peak Provisioning (Heuristic 1:1 mapping)               : {v_max_empirical} AU",
                f" -> [ENGSET] Closed-World Model (Proposed Framework)               : {v_engset_opt} AU",
                f" -> [GROUND TRUTH] Exact requirement to sustain SLA targets        : {v_ground_truth} AU",
                ""
            ]
            logger.info("\n".join(report_baselines))

            self.final_export[variant_name] = {
                "V_avg_float": round(v_avg_float, 4),
                "V_avg_ceil": v_avg,
                "V_max_empirical": v_max_empirical,
                "V_ground_truth": v_ground_truth,
                "V_Erlang": v_erlang_opt,
                "V_Engset": v_engset_opt
            }

        try:
            with open(self.final_export_file, "w") as f:
                json.dump(self.final_export, f, indent=4)
            logger.info("Dimensioning vectors successfully exported to '%s'. Ready for NDE integration.", self.final_export_file)
        except IOError as e:
            logger.error("Failed to write final dimensioning results to JSON: %s", str(e))
            raise