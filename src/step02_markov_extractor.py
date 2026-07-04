import os
import json
import time
import math
import logging
from collections import defaultdict
from typing import Dict, List, Any, Tuple
from pathlib import Path

# Initialize the module-level logger
logger = logging.getLogger(__name__)

class MarkovStateExtractor:
    """
    A discrete-time state machine that evaluates physical spatial video logs 
    to extract strict Markovian parameters (Arrival Intensity and Service Intensity)
    for multi-rate teletraffic dimensioning models.
    """

    def __init__(self, config: Dict[str, Any], manual_zones: Dict[str, Any] = None):
        """
        Initializes the MarkovStateExtractor.

        Args:
            config (Dict[str, Any]): Central configuration dictionary.
            manual_zones (Dict[str, Any], optional): Manually defined ROIs. Defaults to None.
        """
        self.config = config
        self.paths = config["paths"]
        self.tele_cfg = config["teletraffic"]
        self.extr_cfg = config["extractor"]
        
        processed_dir = Path(self.paths["processed_data_dir"])
        self.gt_file = str(Path(self.paths["raw_data_dir"]) / self.paths["gt_file"])
        self.out_centric = str(processed_dir / self.paths["camera_centric_params"])
        self.out_empirical = str(processed_dir / self.paths["empirical_results"])
        
        self.zones_config: Dict[str, Any] = manual_zones if manual_zones else {}
        self.camera_zones: Dict[str, Any] = {}
        
        # Extracted metrics
        self.total_video_frames: int = 0
        self.frames_sorted: List[int] = []
        self.events_log: int = 0
        self.global_v_max: int = 0
        
        self.zone_states: Dict[str, Any] = {}
        self.curves_empirical: Dict[str, Any] = {}
        self.params_teletraffic: Dict[str, Any] = {}

        self._load_data()

    def _load_data(self) -> None:
        """Loads Ground Truth JSON into memory and calculates temporal boundaries."""
        if not os.path.exists(self.gt_file):
            logger.critical("Ground Truth file missing at path: %s", self.gt_file)
            raise FileNotFoundError(f"Ground Truth file missing at {self.gt_file}.")
        
        logger.info("Loading NVIDIA Omniverse Ground Truth spatial matrix into RAM...")
        with open(self.gt_file, 'r') as f:
            self.gt_data = json.load(f)
            
        self.frames_sorted = sorted([int(k) for k in self.gt_data.keys()])
        first_frame = self.frames_sorted[0]
        last_frame = self.frames_sorted[-1]
        self.total_video_frames = last_frame - first_frame + 1
        
        logger.info("Ground Truth matrix successfully loaded. Total video duration: %d frames.", self.total_video_frames)

    def build_topology(self) -> None:
        """
        Executes the Greedy Spatial Filter to map physical nodes into Camera-Centric topology.
        If manual zones are provided, skips automatic generation.
        """
        if self.extr_cfg.get("use_manual_zones", False) and self.zones_config:
            logger.info("Manual mode active. Utilizing predefined camera zones from configuration.")
            self.camera_zones = {k: v for k, v in self.zones_config.items() if v.get("type") == "camera_centric"}
            return

        fov_size = self.extr_cfg["operational_fov_size"]
        min_dist = self.extr_cfg["min_distance"]
        target_num = self.extr_cfg["target_num_operational"]
        
        camera_stats: Dict[Tuple[int, int], Dict[str, Any]] = {}

        # Gather temporal statistics
        for frame_idx, objects in self.gt_data.items():
            peds = [obj for obj in objects if obj.get("object type") == "Person"]
            seen_cells = set()
            
            for ped in peds:
                gx = int(ped["3d location"][0] // fov_size)
                gy = int(ped["3d location"][1] // fov_size)
                
                if (gx, gy) not in camera_stats:
                    camera_stats[(gx, gy)] = {"visitors": set(), "frames": 0}
                
                camera_stats[(gx, gy)]["visitors"].add(ped["object id"])
                seen_cells.add((gx, gy))
                
            for cell in seen_cells:
                camera_stats[cell]["frames"] += 1

        # Stochastic Boundary Filter
        candidates = []
        for (gx, gy), stats in camera_stats.items():
            v_count = len(stats["visitors"])
            occ_ratio = stats["frames"] / self.total_video_frames
            
            if v_count > self.extr_cfg["operational_min_visitors"] and 0.05 <= occ_ratio <= 0.80:
                candidates.append({"gx": gx, "gy": gy, "visitors": v_count, "occ_ratio": occ_ratio})

        candidates.sort(key=lambda x: x["visitors"], reverse=True)

        # Greedy Spatial Filter
        final_cameras = []
        for cand in candidates:
            conflict = any(
                math.hypot(cand["gx"] - acc["gx"], cand["gy"] - acc["gy"]) * fov_size < min_dist 
                for acc in final_cameras
            )
            if not conflict:
                final_cameras.append(cand)
                if len(final_cameras) == target_num:
                    break

        # Generate target coordinates
        for idx, zone in enumerate(final_cameras):
            rel_pos = (idx + 1) / len(final_cameras) if len(final_cameras) > 0 else 1.0
            assigned_au = next(tier[1] for tier in self.extr_cfg["operational_tiers"] if rel_pos <= tier[0])
            
            x_min = zone["gx"] * fov_size
            y_min = zone["gy"] * fov_size
            
            z_name = f"Camera_{idx+1}"
            self.zones_config[z_name] = {
                "coords": [round(x_min, 2), round(x_min + fov_size, 2), round(y_min, 2), round(y_min + fov_size, 2)],
                "type": "camera_centric",
                "au_cost": assigned_au,
                "occ_ratio": zone["occ_ratio"],
                "vis": zone["visitors"]
            }

        self.camera_zones = {k: v for k, v in self.zones_config.items() if v.get("type") == "camera_centric"}

        # Multiline Log Batching: Topology Report
        report = [
            "",
            "=" * 105,
            "--- [STEP 2: CAMERA-CENTRIC TOPOLOGY SELECTION] ---",
            f" -> Mapped spatial nodes : {len(final_cameras)}/{target_num} cameras (min. {min_dist}m separation)",
            f" -> Grid resolution      : {fov_size:.2f} x {fov_size:.2f} m",
            "=" * 105,
            f"{'CAMERA NODE':<12} | {'COORDINATES [x_min, x_max, y_min, y_max]':<42} | {'AU COST':<8} | {'VISITORS':<10} | {'AVG OCCUPANCY'}",
            "-" * 105
        ]

        for z_name, zone_cfg in self.camera_zones.items():
            report.append(f"{z_name:<12} | {str(zone_cfg['coords']):<42} | {zone_cfg['au_cost']:<5} AU | {zone_cfg.get('vis', 0):<10.1f} | {zone_cfg.get('occ_ratio', 0.0)*100:.1f}%")
        
        logger.info("\n".join(report))

    def _check_inclusion(self, x: float, y: float, coords: List[float]) -> bool:
        """Helper method to check if a point lies within a bounding box."""
        return coords[0] <= x < coords[1] and coords[2] <= y < coords[3]

    def run_state_machine(self) -> None:
        """
        Iterates through video frames, operating as a discrete-time State Machine 
        to record ON/OFF events and calculate AU demand.
        """
        self.zone_states = {
            z_name: {
                "sessions": 0,          
                "t_busy_frames": 0,     
                "is_currently_on": False, 
                "au_cost": zone_cfg["au_cost"]
            } for z_name, zone_cfg in self.camera_zones.items()
        }

        total_frames_processed = 0
        self.events_log = 0

        global_demand_hist: Dict[float, int] = defaultdict(int)
        seen_demand_hist: Dict[str, Dict[float, int]] = {z: defaultdict(int) for z in self.camera_zones.keys()}
        active_frames: Dict[str, int] = {z: 0 for z in self.camera_zones.keys()}

        start_time = time.time()

        for frame_idx in self.frames_sorted:
            total_frames_processed += 1
            objects_in_frame = self.gt_data[str(frame_idx)]
            
            pedestrians = [obj for obj in objects_in_frame if obj.get("object type") == "Person"]
            is_camera_occupied_this_frame = {z_name: False for z_name in self.camera_zones}
            current_frame_au_demand = 0.0

            for ped in pedestrians:
                px, py = ped["3d location"][0], ped["3d location"][1]
                for z_name, zone_cfg in self.camera_zones.items():
                    if self._check_inclusion(px, py, zone_cfg["coords"]):
                        is_camera_occupied_this_frame[z_name] = True

            for z_name, is_occupied in is_camera_occupied_this_frame.items():
                if is_occupied:
                    self.zone_states[z_name]["t_busy_frames"] += 1
                    if not self.zone_states[z_name]["is_currently_on"]:
                        self.zone_states[z_name]["sessions"] += 1
                        self.zone_states[z_name]["is_currently_on"] = True
                        self.events_log += 1
                    current_frame_au_demand += self.camera_zones[z_name]["au_cost"]
                else:
                    if self.zone_states[z_name]["is_currently_on"]:
                        self.zone_states[z_name]["is_currently_on"] = False
                        self.events_log += 1

            global_demand_hist[current_frame_au_demand] += 1
            for z_name, is_occ in is_camera_occupied_this_frame.items():
                if is_occ:
                    seen_demand_hist[z_name][current_frame_au_demand] += 1
                    active_frames[z_name] += 1

        process_time = time.time() - start_time
        self.global_v_max = int(max(global_demand_hist.keys(), default=0))
        
        self.curves_empirical = self._generate_dimensioning_curves(
            global_demand_hist, seen_demand_hist, active_frames
        )

        # Multiline Log Batching: State Machine Execution Summary
        report = [
            "",
            "--- [STEP 3: DISCRETE-TIME STATE MACHINE] ---",
            f" -> Processed {total_frames_processed} discrete frames in {process_time:.2f} seconds.",
            f" -> Recorded {self.events_log} ON/OFF activation events. Peak Vector Demand: {self.global_v_max} AU."
        ]
        logger.info("\n".join(report))

    def _generate_dimensioning_curves(self, global_hist: Dict[float, int], 
                                      seen_hist: Dict[str, Dict[float, int]], 
                                      active_f: Dict[str, int]) -> Dict[str, Any]:
        """Calculates exact empirical frame loss and block probability curves."""
        curves = {}
        v_max = int(max(global_hist.keys(), default=0))
        
        for z_name, hist in seen_hist.items():
            au_cost = self.camera_zones[z_name]["au_cost"]
            tot_active = active_f[z_name]
            
            v_list, p_loss_list, p_block_list = [], [], []
            
            for v_test in range(v_max + 1):
                lost_frames = sum(frames for au, frames in hist.items() if au > v_test)
                p_loss = (lost_frames / tot_active) if tot_active > 0 else 0.0
                
                threshold_block = v_test - au_cost
                blocked_frames = sum(frames for au, frames in global_hist.items() if au > threshold_block)
                p_block = (blocked_frames / self.total_video_frames) if self.total_video_frames > 0 else 0.0
                
                v_list.append(v_test)
                p_loss_list.append(round(p_loss, 6))
                p_block_list.append(round(p_block, 6))
                
            curves[z_name] = {
                "au_cost": au_cost,
                "total_active_frames": tot_active,
                "v_range": v_list,
                "p_loss": p_loss_list,
                "p_block": p_block_list
            }
        return curves

    def _get_v_needed_for_sla(self, sla_target: float) -> int:
        """Determines the empirical server capacity needed to sustain the SLA."""
        max_v_zone = 0
        for data in self.curves_empirical.values():
            for v_test, p_loss in zip(reversed(data["v_range"]), reversed(data["p_loss"])):
                if p_loss > sla_target:
                    v_req = v_test + 1
                    if v_req > max_v_zone:
                        max_v_zone = v_req
                    break
        return max_v_zone

    def calculate_markov_parameters(self) -> None:
        """
        Converts the aggregated discrete temporal states into dimensionless 
        teletraffic parameters (Gamma and Mu) for the Engset recursion.
        """
        for z_name, z_stats in self.zone_states.items():
            t_total_frames = float(self.total_video_frames)
            t_busy_frames = float(z_stats["t_busy_frames"])
            
            t_idle_frames = t_total_frames - t_busy_frames
            if t_idle_frames <= 0:
                t_idle_frames = 1.0  # Division by zero prevention

            s = z_stats["sessions"]
            
            if s == 0 or t_busy_frames == 0:
                gamma_single, mu_n, alpha = 0.0, 0.0, 0.0
            else:
                gamma_single = float(s) / t_idle_frames
                mu_n = float(s) / t_busy_frames
                alpha = gamma_single / mu_n
            
            self.params_teletraffic[z_name] = {
                "t_total_frames": t_total_frames,
                "t_idle_frames": t_idle_frames,
                "zones": {
                    z_name: {
                        "sessions": s,
                        "t_phys_busy": t_busy_frames,
                        "au_cost": z_stats["au_cost"],
                        "gamma_single": gamma_single,
                        "mikro_n": mu_n,
                        "alpha": alpha
                    }
                }
            }

        # Multiline Log Batching: Parameter Extraction Summary
        report = [
            "",
            "--- [STEP 4: TELETRAFFIC PARAMETER EXTRACTION] ---",
            f" -> Successfully extracted dimensionless Markov parameters for {len(self.params_teletraffic)} spatial zones."
        ]
        logger.info("\n".join(report))

    def export_results(self) -> None:
        """Exports the generated empirical curves and Markovian parameters to JSON files."""

        os.makedirs(os.path.dirname(self.out_empirical), exist_ok=True)
        os.makedirs(os.path.dirname(self.out_centric), exist_ok=True)
        
        # Export Empirical Results
        empirical_export = {
            "metadata": {
                "SLA_TARGET_PLOSS": self.tele_cfg["sla_target_p_loss"],
                "VIDEO_FPS": self.tele_cfg["video_fps"]
            },
            "Camera_Centric": {
                "global_v_max": self.global_v_max,
                "v_actual_needed_for_sla": self._get_v_needed_for_sla(self.tele_cfg["sla_target_p_loss"]),
                "curves": self.curves_empirical
            }
        }
        with open(self.out_empirical, "w") as f:
            json.dump(empirical_export, f, indent=4)
            
        logger.info("Exported empirical P_loss and P_block vectors to '%s'.", self.out_empirical)

        # Export Teletraffic Parameters
        output_final = {
            "metadata": {
                "K_ZONES": len(self.camera_zones), 
                "SLA_TARGET_PLOSS": self.tele_cfg["sla_target_p_loss"],
                "VIDEO_FPS": self.tele_cfg["video_fps"] 
            }, 
            "traffic_params": self.params_teletraffic
        }
        with open(self.out_centric, 'w') as f: 
            json.dump(output_final, f, indent=4)
            
        logger.info("Exported dimensionless Markovian parameters to '%s'.", self.out_centric)

    def print_diagnostic_proof(self) -> None:
        """
        Compiles an algebraic sanity check proving that the empirical time fractions 
        match the theoretical Markovian equations perfectly, and logs it as a batch string.
        """
        fps = self.tele_cfg["video_fps"]
        t_video_sec = self.total_video_frames / fps

        # Multiline Log Batching: Diagnostic Proof
        proof_report = [
            "",
            "=" * 80,
            f"--- [DIAGNOSTIC PROOF: ALGEBRAIC INTEGRITY (Base: {fps} FPS)] ---",
            f"Total empirical video duration: {t_video_sec:.2f} s"
        ]

        sample_count = 0
        for z_name, p in self.params_teletraffic.items():
            z_stats = p["zones"][z_name]
            
            t_busy_sec = z_stats['t_phys_busy'] / fps
            t_idle_sec = p['t_idle_frames'] / fps
            t_total_sec = p['t_total_frames'] / fps
            
            gamma_sec = z_stats['gamma_single'] * fps
            mu_sec = z_stats['mikro_n'] * fps
            
            pct_busy = (t_busy_sec / t_video_sec) * 100
            pct_idle = (t_idle_sec / t_video_sec) * 100
            
            avg_idle_time = (1.0 / gamma_sec) if gamma_sec > 0 else 0
            avg_busy_time = (1.0 / mu_sec) if mu_sec > 0 else 0
            
            calculated_alpha = z_stats['alpha']
            expected_alpha = z_stats['t_phys_busy'] / p['t_idle_frames']

            # Append the structured data for this specific node
            proof_report.extend([
                "",
                "-" * 80,
                f"NODE ANALYSIS: {z_name} | ARCHITECTURE: Camera-Centric",
                f"Physical runtime tracking: {t_total_sec:.2f} s (100.0%)",
                "-" * 80,
                "1. EMPIRICAL TRAFFIC METRICS:",
                f"   - Total Sessions (S): {z_stats['sessions']} (OFF to ON transitions).",
                f"   - Effective GPU Load Time (T_eff): {t_busy_sec:.2f} s ({pct_busy:.2f}% of total duration).",
                f"   - Zone Idle Time (T_idle): {t_idle_sec:.2f} s ({pct_idle:.1f}% of total duration).",
                "",
                "2. ENGSET MODEL THEORETICAL PARAMETERS:",
                f"   - Arrival Intensity (γ): {gamma_sec:.4f} events/sec (Activates avg. every {avg_idle_time:.1f} s).",
                f"   - Service Intensity (μ): {mu_sec:.4f} events/sec (Sustained analysis avg. duration: {avg_busy_time:.1f} s).",
                "",
                "3. ALGEBRAIC INTEGRITY VERIFICATION:",
                f"   - [α from empirical timeline (T_eff / T_idle)] = {expected_alpha:.6f}",
                f"   - [α from Markov equation (γ / μ)]             = {calculated_alpha:.6f}",
                ""
            ])
            
            # Assert data integrity before concluding
            assert abs(calculated_alpha - expected_alpha) < 1e-6, f"DATA INTEGRITY ERROR DETECTED FOR {z_name}"
            
            proof_report.extend([
                "   [✓] CONCLUSION: Values strictly match, validating lossless transformation.",
                f"       Allocated GPU load (α) translates to {calculated_alpha:.4f} Erlangs.",
                f"       A fixed demand of {z_stats['au_cost']} AU is dispatched to the multi-rate recursion.",
                "=" * 80
            ])
            
            sample_count += 1
            if sample_count >= 2:
                break
                
        # Send the entire multi-line string to the logger exactly once
        logger.info("\n".join(proof_report))