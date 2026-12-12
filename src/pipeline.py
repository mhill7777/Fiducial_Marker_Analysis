import argparse
import os
from pathlib import Path
import time
import cv2
from typing import List, Dict

# Handle both direct script execution and package module execution
try:
    from .base_detector import MarkerDetection, BaseDetector, rotation_matrix_to_quaternion, square_pose
    from .topotag_detector import TopoTagDetector
    from .apriltag_detector import AprilTagDetector
    from .cctag_detector import CCTagDetector
except ImportError:
    from base_detector import MarkerDetection, BaseDetector, rotation_matrix_to_quaternion, square_pose
    from topotag_detector import TopoTagDetector
    from apriltag_detector import AprilTagDetector
    from cctag_detector import CCTagDetector

class OpenCVArucoDetector(BaseDetector):
    """Detect ArUco markers and estimate calibrated square-marker pose."""

    def __init__(self, dictionary_id=cv2.aruco.DICT_6X6_250, calibration=None, tag_size_m=0.05):
        super().__init__("ArUco")
        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        self.detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        self.calibration = calibration
        self.tag_size_m = tag_size_m

    def detect(self, image_path: str) -> List[MarkerDetection]:
        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Could not read {image_path}")
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return []

        detections = []
        for marker_id, points in zip(ids.flatten(), corners):
            position, quaternion, baseline_z = None, None, None
            if self.calibration is not None:
                position, rotation = square_pose(
                    points, self.tag_size_m, self.calibration, cv2.SOLVEPNP_SQPNP,
                )
                if rotation is not None:
                    quaternion = rotation_matrix_to_quaternion(rotation)
                baseline, _ = square_pose(
                    points, self.tag_size_m, self.calibration, cv2.SOLVEPNP_ITERATIVE,
                )
                if baseline is not None:
                    baseline_z = baseline[2]
            detections.append(MarkerDetection(
                id=int(marker_id), position_xyz=position, rotation_quat=quaternion,
                center_xy=points.reshape(4, 2).mean(axis=0).tolist(), baseline_z_m=baseline_z,
            ))
        return detections




class MarkerPipeline:
    def __init__(self):
        self.detectors = [
            OpenCVArucoDetector(),
            TopoTagDetector(),
            AprilTagDetector(),
            CCTagDetector()
        ]

    def evaluate_image(self, image_path: str) -> Dict[str, List[MarkerDetection]]:
        """Evaluate a single image across all registered detectors."""
        results = {}
        for detector in self.detectors:
            try:
                detections = detector.detect(image_path)
                results[detector.name] = detections
            except Exception as e:
                print(f"[ERROR] {detector.name}: {e}")
                results[detector.name] = []
        return results

    def run_live_video(self, camera_index: int = 2, width: int = 1280, height: int = 720, fps: int = 30):
        print(f"\n[PIPELINE] Initializing camera index {camera_index} ({width}x{height} @ {fps}fps)...")
        
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)

        for _ in range(10): 
            cap.read()
            
        ok, test_frame = cap.read()
        if not ok:
            print("[ERROR] Failed to grab frame from camera.")
            cap.release()
            return

        win_name = "Multi-Detector Live Pipeline"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 960, 540)

        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        temp_img_path = os.path.join(project_root, "data", "live_temp_frame.png")
        os.makedirs(os.path.dirname(temp_img_path), exist_ok=True)

        print("[PIPELINE] Live video feed started.")
        print("  Controls:")
        print("    [SPACE] : Evaluate current frame")
        print("    [C]     : Toggle continuous live evaluation mode")
        print("    [Q]     : Quit")

        continuous_mode = False
        last_eval_results = {}

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            display_frame = frame.copy()
            h, w = display_frame.shape[:2]

            cv2.rectangle(display_frame, (0, 0), (w, 50), (31, 78, 121), -1)
            mode_str = "CONTINUOUS LIVE" if continuous_mode else "PAUSED / MANUAL"
            cv2.putText(display_frame, f"Marker Pipeline | Mode: {mode_str}", 
                        (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.rectangle(display_frame, (0, h - 45), (w, h), (20, 20, 20), -1)
            cv2.putText(display_frame, "[SPACE]: Eval  |  [C]: Cont.  |  [Q]: Quit", 
                        (15, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 2, cv2.LINE_AA)

            y_offset = 85
            for det_name, detections in last_eval_results.items():
                status_color = (0, 255, 0) if detections else (0, 0, 255)
                cv2.putText(display_frame, f"[{det_name}] Detections: {len(detections)}", 
                            (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)
                y_offset += 25
                for det in detections:
                    pos_str = f"ID {det.id}"
                    cv2.putText(display_frame, f"  -> {pos_str}", 
                                (30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                    y_offset += 22

            cv2.imshow(win_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("c"), ord("C")):
                continuous_mode = not continuous_mode
                print(f"[PIPELINE] Continuous mode {'enabled' if continuous_mode else 'disabled'}")
            elif key in (ord(" "), 13) or continuous_mode:
                cv2.imwrite(temp_img_path, frame)
                last_eval_results = {}
                for detector in self.detectors:
                    t_start = time.time()
                    dets = detector.detect(temp_img_path)
                    elapsed = (time.time() - t_start) * 1000
                    last_eval_results[detector.name] = dets
                    print(f"[{detector.name}] Found {len(dets)} marker(s) in {elapsed:.1f}ms")

        cap.release()
        cv2.destroyAllWindows()
        print("[PIPELINE] Live video session closed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preview detector output on a still image or live camera.")
    parser.add_argument("image", nargs="?", default=Path(__file__).resolve().parents[1] / "data" / "live_temp_frame.png")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--camera-index", type=int, default=2)
    args = parser.parse_args()
    pipeline = MarkerPipeline()
    if args.live:
        pipeline.run_live_video(camera_index=args.camera_index)
    else:
        results = pipeline.evaluate_image(str(args.image))
        for name, detections in results.items():
            print(f"{name}: {len(detections)} detections")
            for detection in detections:
                print(detection)
