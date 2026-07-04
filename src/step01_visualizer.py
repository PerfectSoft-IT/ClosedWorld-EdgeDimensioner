import os
import sys
import cv2
import math
import json
import logging
import numpy as np
from typing import Dict, List, Tuple, Any

# Initialize the module-level logger
logger = logging.getLogger(__name__)

class WarehouseVisualizer:
    """
    A 2D Bird's-Eye View (BEV) rendering engine for warehouse spatial data.
    Projects 3D bounding boxes into a flattened 2D plane with 3D perspective 
    and provides an interactive UI for extracting Camera-Centric teletraffic zones.
    """

    def __init__(self, config: Dict[str, Any], calib_file: str, gt_file: str, map_file: str):
        """
        Initializes the visualizer with configuration and data paths.

        Args:
            config (Dict[str, Any]): Configuration dictionary containing UI limits and paths.
            calib_file (str): Path to the calibration JSON file.
            gt_file (str): Path to the ground truth JSON file.
            map_file (str): Path to the base map PNG image.
        """
        for f_name in [calib_file, gt_file, map_file]:
            if not os.path.exists(f_name):
                logger.critical("Missing required dependency: %s", f_name)
                sys.exit(1)

        self.map_img: np.ndarray = cv2.imread(map_file)
        self.map_height: int = self.map_img.shape[0]
        self.map_width: int = self.map_img.shape[1]

        with open(calib_file, 'r') as f:
            self.calib_data: Dict[str, Any] = json.load(f)

        with open(gt_file, 'r') as f:
            self.gt_data: Dict[str, Any] = json.load(f)

        cam0 = self.calib_data['sensors'][0]
        self.scale: float = float(cam0['scaleFactor'])
        self.trans_x: float = float(cam0['translationToGlobalCoordinates']['x'])
        self.trans_y: float = float(cam0['translationToGlobalCoordinates']['y'])

        # Playback configuration dynamically loaded
        vis_config = config.get("visualizer", {})
        self.start_frame: int = vis_config.get("start_frame", 0)
        self.end_frame: int = vis_config.get("end_frame", 999999)
        self.playback_speed_ms: int = vis_config.get("playback_speed_ms", 30)
        self.window_width: int = vis_config.get("window_width", 1400)
        self.window_height: int = vis_config.get("window_height", 800)
        
        # Projection and rendering parameters
        self.camera_altitude: float = 100.0
        self.shadow_radius_base: int = 70

        # Navigation and UI state
        self.zoom: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.is_dragging: bool = False
        self.last_mouse_x: int = 0
        self.last_mouse_y: int = 0
        self.mouse_real_x: float = 0.0
        self.mouse_real_y: float = 0.0

        # Global map offset (for precise calibration correction)
        self.global_offset_x: int = 0
        self.global_offset_y: int = 0

        # Zone extraction state
        self.click_state: int = 0
        self.pt1: Tuple[float, float] = (0.0, 0.0)

        # Active session states
        self.current_frame_idx: int = 0
        self.camera_toggles: Dict[str, bool] = {
            s['id']: True for s in self.calib_data.get('sensors', []) if s.get('type') == 'camera'
        }
        self.ui_boxes: Dict[str, Tuple[int, int, int, int]] = {}
        self.all_lines_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
        
        self.window_name: str = "NVIDIA Radar - Player V5 (3D Wireframe)"

    def world_to_map(self, real_x: float, real_y: float) -> Tuple[float, float]:
        """Converts real-world coordinates to pixel coordinates on the 2D map."""
        pixel_x = (real_x + self.trans_x) * self.scale + self.global_offset_x
        pixel_y = self.map_height - ((real_y + self.trans_y) * self.scale) + self.global_offset_y
        return pixel_x, pixel_y

    def project_3d_to_bev(self, real_x: float, real_y: float, real_z: float) -> Tuple[float, float]:
        """
        Projects 3D coordinates into a 2D map plane mimicking a virtual camera 
        suspended above the warehouse (Pinhole camera model).
        """
        px, py = self.world_to_map(real_x, real_y)
        
        center_x = self.map_width / 2.0
        center_y = self.map_height / 2.0
        
        # Perspective scale evaluation
        scale_p = self.camera_altitude / (self.camera_altitude - real_z) if self.camera_altitude > real_z else 1.0
        
        final_x = center_x + (px - center_x) * scale_p
        final_y = center_y + (py - center_y) * scale_p
        
        return final_x, final_y

    def map_to_world(self, pixel_x: float, pixel_y: float) -> Tuple[float, float]:
        """Converts pixel coordinates from the 2D map back to real-world coordinates."""
        real_x = ((pixel_x - self.global_offset_x) / self.scale) - self.trans_x
        real_y = ((self.map_height - (pixel_y - self.global_offset_y)) / self.scale) - self.trans_y
        return real_x, real_y

    def on_trackbar(self, val: int) -> None:
        """Handles trackbar events to change the current frame."""
        self.current_frame_idx = val

    def mouse_callback(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        """Handles mouse interactions for navigation, toggling overlays, and defining zones."""
        orig_x = (x - self.pan_x) / self.zoom
        orig_y = (y - self.pan_y) / self.zoom
        self.mouse_real_x, self.mouse_real_y = self.map_to_world(orig_x, orig_y)

        if event == cv2.EVENT_LBUTTONDOWN:
            # Checkbox overlay handling
            if self.all_lines_box[0] <= x <= self.all_lines_box[2] and self.all_lines_box[1] <= y <= self.all_lines_box[3]:
                state = not any(self.camera_toggles.values())
                for c in self.camera_toggles: 
                    self.camera_toggles[c] = state
                return
                
            for cid, box in self.ui_boxes.items():
                if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                    self.camera_toggles[cid] = not self.camera_toggles[cid]
                    return

            # Spatial Zone Extractor Tool (User-facing CLI output)
            if self.click_state == 0:
                self.pt1 = (self.mouse_real_x, self.mouse_real_y)
                self.click_state = 1
                print(f" -> [ZONE TOOL] Anchor point 1 registered at [X: {self.pt1[0]:.2f}, Y: {self.pt1[1]:.2f}]. Please select the opposite corner.")
            else:
                pt2 = (self.mouse_real_x, self.mouse_real_y)
                self.click_state = 0
                x_min, x_max = min(self.pt1[0], pt2[0]), max(self.pt1[0], pt2[0])
                y_min, y_max = min(self.pt1[1], pt2[1]), max(self.pt1[1], pt2[1])
                print("\n" + "=" * 60)
                print("[ZONE TOOL] SPATIAL BOUNDARY GENERATED")
                print("Copy the following snippet into your 'config.yaml' under 'manual_zones':")
                print(f"\"Custom_Zone\": {{\"coords\": [{x_min:.2f}, {x_max:.2f}, {y_min:.2f}, {y_max:.2f}]}}")
                print("=" * 60 + "\n")

        elif event == cv2.EVENT_MOUSEWHEEL:
            zoom_factor = 1.1 if (flags >> 16) > 0 else 0.9
            new_zoom = max(0.2, min(self.zoom * zoom_factor, 15.0))
            self.pan_x = x - orig_x * new_zoom
            self.pan_y = y - orig_y * new_zoom
            self.zoom = new_zoom
        elif event in [cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN]:
            self.is_dragging = True
            self.last_mouse_x, self.last_mouse_y = x, y
        elif event == cv2.EVENT_MOUSEMOVE and self.is_dragging:
            self.pan_x += (x - self.last_mouse_x)
            self.pan_y += (y - self.last_mouse_y)
            self.last_mouse_x, self.last_mouse_y = x, y
        elif event in [cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP]:
            self.is_dragging = False

    def play(self) -> None:
        """Main execution loop for rendering the warehouse and handling user inputs."""
        logger.info("Initializing Ground Truth spatial matrices into the rendering pipeline.")
        
        cameras_raw = {}
        for sensor in self.calib_data.get('sensors', []):
            if sensor.get('type') == 'camera':
                cx, cy = sensor['coordinates']['x'], sensor['coordinates']['y']
                extr = sensor['extrinsicMatrix']
                intr = sensor['intrinsicMatrix']
                
                # Full reconstruction of the rotation matrix R
                R = np.array([row[:3] for row in extr[:3]]) if isinstance(extr[0], list) else np.array(extr).reshape(4, 4)[:3, :3]
                
                # Extracting lens parameters
                if isinstance(intr[0], list):
                    fx, fy = intr[0][0], intr[1][1]
                    cx_p, cy_p = intr[0][2], intr[1][2]
                else:
                    fx, fy = intr[0], intr[4]
                    cx_p, cy_p = intr[2], intr[5]

                # Camera viewing direction in the world coordinate system
                fwd_w = R[2, :2] 
                cam_angle = math.degrees(math.atan2(-fwd_w[1], fwd_w[0]))
                
                max_delta_deg = 0
                # Accurate 3D spatial analysis of frame corners
                for u in [0, 1920]:
                    for v in [0, 1080]:
                        ray_cam = np.array([(u - cx_p) / fx, (v - cy_p) / fy, 1.0])
                        ray_world = np.dot(R.T, ray_cam)
                        ray_ang = math.atan2(-ray_world[1], ray_world[0])
                        cam_ang_rad = math.atan2(-fwd_w[1], fwd_w[0])
                        
                        delta = ray_ang - cam_ang_rad
                        delta = (delta + math.pi) % (2 * math.pi) - math.pi
                        max_delta_deg = max(max_delta_deg, math.degrees(abs(delta)))
                
                # Safety multiplier (1.15x) expanding the symmetric cone
                half_fov_deg = max_delta_deg * 1.15
                
                cameras_raw[sensor['id']] = {
                    'x_real': cx, 'y_real': cy, 'dir': cam_angle, 'half_fov': half_fov_deg
                }

        frames = sorted([int(k) for k in self.gt_data.keys() if self.start_frame <= int(k) <= self.end_frame])
        if not frames:
            logger.error("No valid frames detected within the specified temporal range.")
            return

        # Headless environment protection
        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, self.window_width, self.window_height)
            cv2.setMouseCallback(self.window_name, self.mouse_callback)
            cv2.createTrackbar("Playback", self.window_name, 0, len(frames)-1, self.on_trackbar)
        except cv2.error as display_err:
            logger.warning("Display environment not detected or OpenCV window creation failed. Skipping interactive visualization.")
            return

        is_paused = False

        # User-facing CLI instructions
        print("\n" + "=" * 60)
        print("[READY] Visualizer engine active and awaiting input.")
        print("-" * 60)
        print("MAP CALIBRATION:")
        print("If the grid requires alignment, use the [W], [S], [A], [D] keys")
        print("to adjust the map offset. Press [P] to print values to the console.")
        print("-" * 60)
        print("CONTROLS:")
        print("[SPACE]       = Toggle Play / Pause")
        print("[LEFT CLICK]  = Define Spatial Zone (Click twice for bounding box)")
        print("=" * 60 + "\n")

        while True:
            frame = frames[self.current_frame_idx]
            
            M = np.float32([[self.zoom, 0, self.pan_x], [0, self.zoom, self.pan_y]])
            display_img = cv2.warpAffine(self.map_img, M, (self.map_width, self.map_height), flags=cv2.INTER_LINEAR)
            overlay = display_img.copy()

            def to_screen(px: float, py: float) -> Tuple[int, int]:
                return int(px * self.zoom + self.pan_x), int(py * self.zoom + self.pan_y)

            # 1. Render Cameras and FOV Cones
            cameras_screen = {}
            for cid, cam in cameras_raw.items():
                px, py = self.world_to_map(cam['x_real'], cam['y_real'])
                sx, sy = to_screen(px, py)
                cameras_screen[cid] = (sx, sy)
                
                r = int(self.shadow_radius_base * self.zoom) 
                cam_fov = cam['half_fov'] 
                
                # FOV Shadow
                cv2.ellipse(overlay, (sx, sy), (r, r), cam['dir'], -cam_fov, cam_fov, (0, 255, 255), -1)
                
                # Camera boundaries
                p1 = (int(sx + r * math.cos(math.radians(cam['dir'] - cam_fov))), int(sy + r * math.sin(math.radians(cam['dir'] - cam_fov))))
                p2 = (int(sx + r * math.cos(math.radians(cam['dir'] + cam_fov))), int(sy + r * math.sin(math.radians(cam['dir'] + cam_fov))))
                cv2.line(display_img, (sx, sy), p1, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.line(display_img, (sx, sy), p2, (0, 0, 255), 1, cv2.LINE_AA)

                radius = max(4, int(6 * self.zoom))
                cv2.circle(display_img, (sx, sy), radius, (255, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(display_img, (sx, sy), radius, (255, 255, 255), 1, cv2.LINE_AA)
                cam_num = cid.split('_')[1].lstrip('0') or '0'
                cv2.putText(display_img, f"C{cam_num}", (sx - 10, sy - 15), cv2.FONT_HERSHEY_SIMPLEX, max(0.4, 0.4*self.zoom), (255, 255, 255), 1, cv2.LINE_AA)

            cv2.addWeighted(overlay, 0.15, display_img, 0.85, 0, display_img)

            # 2. Render 3D Objects and Dynamic Line of Sight
            for obj in self.gt_data.get(str(frame), []):
                loc = obj.get("3d location")
                scale = obj.get("3d bounding box scale")
                rot = obj.get("3d bounding box rotation")
                obj_type = obj.get("object type", "Unknown")
                visible_cams = obj.get("2d bounding box visible", {})

                if loc and scale and rot:
                    cx, cy, cz = loc[0], loc[1], loc[2]
                    w, l, h = float(scale[0]), float(scale[1]), float(scale[2])
                    yaw = float(rot[2])
                    
                    corners_2d = [(w/2, l/2), (-w/2, l/2), (-w/2, -l/2), (w/2, -l/2)]
                    bottom_pts = []
                    top_pts = []

                    for bx, by in corners_2d:
                        rx = bx * math.cos(yaw) - by * math.sin(yaw)
                        ry = bx * math.sin(yaw) + by * math.cos(yaw)
                        
                        b_px, b_py = self.project_3d_to_bev(cx + rx, cy + ry, cz - h/2)
                        t_px, t_py = self.project_3d_to_bev(cx + rx, cy + ry, cz + h/2)
                        
                        bottom_pts.append(to_screen(b_px, b_py))
                        top_pts.append(to_screen(t_px, t_py))

                    bottom_poly = np.array([bottom_pts], dtype=np.int32)
                    top_poly = np.array([top_pts], dtype=np.int32)
                    color = (255, 0, 255) if 'Truck' in obj_type or 'Forklift' in obj_type else (0, 255, 0)
                    
                    obj_sx, obj_sy = to_screen(*self.project_3d_to_bev(cx, cy, cz))
                    
                    # Evaluate Line of Sight constraints
                    for cam_id in visible_cams.keys():
                        if cam_id in cameras_screen and self.camera_toggles.get(cam_id, False):
                            cam_sx, cam_sy = cameras_screen[cam_id]
                            cv2.line(display_img, (cam_sx, cam_sy), (obj_sx, obj_sy), (0, 200, 200), max(1, int(1.5*self.zoom)), cv2.LINE_AA)
                    
                    for bp, tp in zip(bottom_pts, top_pts):
                        cv2.line(display_img, tuple(bp), tuple(tp), color, max(1, int(0.8*self.zoom)), cv2.LINE_AA)
                    
                    cv2.polylines(display_img, bottom_poly, True, color, max(1, int(0.8*self.zoom)), cv2.LINE_AA)
                    cv2.polylines(display_img, top_poly, True, color, max(1, int(1.5*self.zoom)), cv2.LINE_AA)
                    
                    cv2.putText(display_img, str(obj.get('object id')), (obj_sx - 10, obj_sy - 10), cv2.FONT_HERSHEY_SIMPLEX, max(0.4, 0.4*self.zoom), (255, 255, 255), 1, cv2.LINE_AA)

            h, w = display_img.shape[:2]

            # 3. Render Heads-Up Display (HUD) Info Panel
            cv2.rectangle(display_img, (10, 10), (380, 200), (20, 20, 20), -1)
            status_text = "PAUSED" if is_paused else "PLAYING"
            status_color = (0, 0, 255) if is_paused else (0, 255, 0)
            cv2.putText(display_img, f"FRAME: {frame} | {status_text}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 1, cv2.LINE_AA)
            cv2.putText(display_img, f"MOUSE: X = {self.mouse_real_x:.2f}m, Y = {self.mouse_real_y:.2f}m", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            
            cv2.putText(display_img, "LEGEND:", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.rectangle(display_img, (20, 115), (32, 127), (255, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(display_img, "Vehicles / Machinery (3D)", (40, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.rectangle(display_img, (20, 135), (32, 147), (0, 255, 0), -1, cv2.LINE_AA)
            cv2.putText(display_img, "Pedestrians (3D)", (40, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(display_img, (26, 161), 5, (255, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(display_img, (26, 161), 5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(display_img, "Camera Node + FOV", (40, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(display_img, (20, 180), (32, 180), (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(display_img, "Line of Sight Active", (40, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            # 4. Render HUD Toggles Panel
            panel_w = 160
            panel_x = w - panel_w - 10
            cv2.rectangle(display_img, (panel_x, 10), (w - 10, 60 + len(self.camera_toggles)*25 + 20), (20, 20, 20), -1)
            cv2.putText(display_img, "LoS VISIBILITY:", (panel_x + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            
            all_on = any(self.camera_toggles.values())
            self.all_lines_box = (panel_x + 10, 40, panel_x + 25, 55)
            c_color = (0, 255, 0) if all_on else (80, 80, 80)
            cv2.rectangle(display_img, (self.all_lines_box[0], self.all_lines_box[1]), (self.all_lines_box[2], self.all_lines_box[3]), c_color, -1, cv2.LINE_AA)
            cv2.putText(display_img, "ALL CAMERAS", (self.all_lines_box[2] + 10, self.all_lines_box[3] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

            y_offset = 70
            for cid in sorted(self.camera_toggles.keys()):
                box = (panel_x + 10, y_offset, panel_x + 25, y_offset + 15)
                self.ui_boxes[cid] = box
                c_color = (0, 255, 0) if self.camera_toggles[cid] else (80, 80, 80)
                cv2.rectangle(display_img, (box[0], box[1]), (box[2], box[3]), c_color, -1, cv2.LINE_AA)
                cam_num = cid.split('_')[1].lstrip('0') or '0'
                cv2.putText(display_img, f"Camera {cam_num}", (box[2] + 10, box[3] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                y_offset += 25

            cv2.imshow(self.window_name, display_img)

            # 5. Handle Keyboard Events and Session State
            key = cv2.waitKey(50 if is_paused else self.playback_speed_ms) & 0xFF
            
            if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                logger.info("Window actively closed by the user. Terminating the visualizer session.")
                break

            if key == 32: 
                is_paused = not is_paused
            elif key == ord('w'): self.global_offset_y -= 5
            elif key == ord('s'): self.global_offset_y += 5
            elif key == ord('a'): self.global_offset_x -= 5
            elif key == ord('d'): self.global_offset_x += 5
            elif key == ord('p'): 
                # User-facing CLI output
                print("\n" + "=" * 60)
                print("[CALIBRATION] CURRENT GLOBAL OFFSET VALUES:")
                print("Use these values to hardcode the map alignment if necessary.")
                print(f"GLOBAL_OFFSET_X = {self.global_offset_x}")
                print(f"GLOBAL_OFFSET_Y = {self.global_offset_y}")
                print("=" * 60 + "\n")
            elif key == ord('q') or key == 27:
                logger.info("Termination sequence initiated. Releasing UI resources.")
                cv2.destroyAllWindows()
                cv2.waitKey(1)
                break
            
            if not is_paused: 
                self.current_frame_idx += 1
                if self.current_frame_idx >= len(frames): 
                    self.current_frame_idx = 0
                cv2.setTrackbarPos("Playback", self.window_name, self.current_frame_idx)