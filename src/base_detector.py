from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class MarkerDetection:
    id: int
    position_xyz: Optional[List[float]] = None  # camera coordinates in meters
    rotation_quat: Optional[List[float]] = None  # [qw, qx, qy, qz]
    confidence: Optional[float] = None
    center_xy: Optional[List[float]] = None  # image coordinates in pixels
    baseline_z_m: Optional[float] = None


class BaseDetector(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def detect(self, image_path: str) -> List[MarkerDetection]:
        """Return decoded markers, including metric pose when available."""


@dataclass(frozen=True)
class CameraCalibration:
    image_size: tuple[int, int]
    matrix: np.ndarray
    distortion: np.ndarray


def square_pose(corners, size_m, calibration, flags):
    half = size_m / 2
    object_points = np.array(
        [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]],
        dtype=np.float64,
    )
    try:
        ok, rotation, translation = cv2.solvePnP(
            object_points, corners.reshape(4, 2).astype(np.float64),
            calibration.matrix, calibration.distortion, flags=flags,
        )
    except cv2.error:
        return None, None
    if not ok or not np.isfinite(translation).all() or translation[2, 0] <= 0:
        return None, None
    return translation.ravel().tolist(), cv2.Rodrigues(rotation)[0]


def rotation_matrix_to_quaternion(R: np.ndarray) -> List[float]:
    """Convert a 3x3 rotation matrix to a [qw, qx, qy, qz] quaternion."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S
    return [float(qw), float(qx), float(qy), float(qz)]
