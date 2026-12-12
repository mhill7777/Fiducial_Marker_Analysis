import cv2
import numpy as np
from pupil_apriltags import Detector

try:
    from .base_detector import BaseDetector, CameraCalibration, MarkerDetection, rotation_matrix_to_quaternion, square_pose
except ImportError:
    from base_detector import BaseDetector, CameraCalibration, MarkerDetection, rotation_matrix_to_quaternion, square_pose


class AprilTagDetector(BaseDetector):
    def __init__(self, tag_size: float = 0.05, calibration: CameraCalibration | None = None):
        super().__init__("AprilTag")
        self.at_detector = Detector(
            families="tag36h11",
            nthreads=2,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
        )
        self.tag_size = tag_size
        self.calibration = calibration

    def detect(self, image_path: str) -> list[MarkerDetection]:
        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Could not read {image_path}")
        decoded = self.at_detector.detect(gray)
        poses = {}
        if decoded and self.calibration is not None:
            matrix = self.calibration.matrix
            rectified = cv2.undistort(gray, matrix, self.calibration.distortion)
            camera_params = (matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2])
            for result in self.at_detector.detect(
                rectified, estimate_tag_pose=True, camera_params=camera_params, tag_size=self.tag_size,
            ):
                poses.setdefault(result.tag_id, []).append(result)

        detections = []
        for result in decoded:
            position, quaternion, baseline_z = None, None, None
            if self.calibration is not None:
                baseline, _ = square_pose(
                    result.corners[[1, 0, 3, 2]], self.tag_size, self.calibration, cv2.SOLVEPNP_ITERATIVE,
                )
                if baseline is not None:
                    baseline_z = baseline[2]
                candidates = poses.get(result.tag_id, [])
                if len(candidates) == 1:
                    pose = candidates[0]
                    translation = pose.pose_t.ravel()
                    if np.isfinite(translation).all() and translation[2] > 0 and np.isfinite(pose.pose_R).all():
                        position = translation.tolist()
                        quaternion = rotation_matrix_to_quaternion(pose.pose_R)
            detections.append(MarkerDetection(
                id=int(result.tag_id), position_xyz=position, rotation_quat=quaternion,
                center_xy=result.center.tolist(), baseline_z_m=baseline_z,
            ))
        return detections
