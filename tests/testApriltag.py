"""Check the research AprilTag detector on a generated tag at known depth."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.apriltag_detector import AprilTagDetector
from src.base_detector import CameraCalibration


def main():
    calibration = CameraCalibration(
        (640, 480), np.array([[800., 0., 319.5], [0., 800., 239.5], [0., 0., 1.]]), np.zeros(5),
    )
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    frame = np.full((480, 640), 255, dtype=np.uint8)
    frame[190:290, 270:370] = cv2.aruco.generateImageMarker(dictionary, 7, 100)
    with TemporaryDirectory(prefix="apriltag-sample-") as scratch:
        image = str(Path(scratch) / "tag.png")
        if not cv2.imwrite(image, frame):
            raise RuntimeError("Could not write the test marker.")
        results = AprilTagDetector(tag_size=0.05, calibration=calibration).detect(image)
    if len(results) != 1 or results[0].id != 7 or results[0].position_xyz is None:
        raise SystemExit(f"Expected one AprilTag ID 7 with native pose, got {results}")
    z = results[0].position_xyz[2]
    if abs(z - 0.40) >= 0.01:
        raise SystemExit(f"Expected synthetic depth near 0.40 m, got {z:.3f} m")
    print(f"AprilTag decoded ID 7 and estimated a depth of {z:.3f} m.")


if __name__ == "__main__":
    main()
