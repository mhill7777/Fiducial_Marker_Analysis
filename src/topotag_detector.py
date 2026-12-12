import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List

import cv2
import numpy as np

try:
    from .base_detector import BaseDetector, CameraCalibration, MarkerDetection
except ImportError:
    from base_detector import BaseDetector, CameraCalibration, MarkerDetection


class TopoTagFrameError(RuntimeError):
    """The native detector crashed while processing a single frame."""


class TopoTagDetector(BaseDetector):
    def __init__(self, calibration: CameraCalibration | None = None, tag_size_m: float | None = None):
        super().__init__("TopoTag")
        self.root = Path(__file__).resolve().parents[1] / "external" / "topotag"
        self.exe_path = self.root / "build" / "Release" / "TopoTag.exe"
        if not self.exe_path.is_file():
            self.exe_path = self.root / "build" / "TopoTag.exe"
        self.calibration = calibration
        self.tag_size_m = tag_size_m

    def _write_config(self, work_dir: Path):
        config = work_dir / "config"
        config.mkdir()
        source = self.root / "config" / "topotag_detection_params.yml"
        text = source.read_text(encoding="utf-8")
        match = re.search(r'^tagModelFile:\s*"([^"]+)"', text, re.MULTILINE)
        if match is None:
            raise RuntimeError("TopoTag model path is missing from the configuration.")
        model = Path(match[1])
        model_dir = work_dir / model.parent
        model_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / model, work_dir / model)
        target = config / source.name
        if self.calibration is None:
            target.write_text(text, encoding="utf-8")
            return

        source_config = cv2.FileStorage(str(source), cv2.FILE_STORAGE_READ)
        try:
            bit_size = int(source_config.getNode("tagBitSize").real())
            bin_factor = source_config.getNode("binFactor").real()
        finally:
            source_config.release()

        output = cv2.FileStorage(str(target), cv2.FILE_STORAGE_WRITE)
        if not output.isOpened():
            raise RuntimeError("Could not write the trial TopoTag configuration.")
        try:
            output.write("tagModelFile", match[1])
            output.write("tagBitSize", bit_size)
            output.write("tagLength", self.tag_size_m)
            output.write("binFactor", bin_factor)
            output.write("cameraMatrix", self.calibration.matrix)
            output.write("distortionCoefficients", self.calibration.distortion.reshape(-1, 1))
        finally:
            output.release()

    def detect(self, image_path: str) -> List[MarkerDetection]:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read {image_path}")
        with TemporaryDirectory(prefix="topotag-") as scratch:
            work_dir = Path(scratch)
            self._write_config(work_dir)
            data_dir = work_dir / "data"
            data_dir.mkdir()
            if not cv2.imwrite(str(data_dir / "TopoTag_3x3_circle.png"), image):
                raise RuntimeError("Could not stage the input frame for TopoTag.")
            result = subprocess.run(
                [str(self.exe_path)], cwd=work_dir, capture_output=True,
                text=True, errors="replace", timeout=30,
            )

        # The bundled C++ driver returns -1 when DetectTopotag reports no tag.
        # Config paths, model copying and image staging are checked above.
        if result.returncode in (-1, 4294967295) and not result.stderr.strip():
            return []
        if result.returncode in (0xC0000005, -1073741819):
            raise TopoTagFrameError("TopoTag exited with Windows access violation 0xC0000005.")
        if result.returncode:
            raise RuntimeError(f"TopoTag exited with {result.returncode}: {result.stderr.strip() or result.stdout.strip()}")
        matches = re.findall(
            r"TagID:\s*(\d+)\s*\n[^\n]*Rotation:\s*([^\n]+)\n[^\n]*Position:\s*([^\n]+)",
            result.stdout,
        )
        count = re.search(r"(\d+) topotags in current image", result.stdout)
        if count is None or len(matches) != int(count[1]):
            raise RuntimeError(f"Unexpected TopoTag output: {result.stdout.strip()}")
        detections = []
        for marker_id, rotation, position in matches:
            xyz = [float(value) for value in position.split(",")]
            quat = [float(value) for value in rotation.split(",")]
            if self.calibration is None or len(xyz) != 3 or not np.isfinite(xyz).all() or xyz[2] <= 0:
                xyz = None
            if xyz is None or len(quat) != 4 or not np.isfinite(quat).all():
                quat = None
            detections.append(MarkerDetection(int(marker_id), xyz, quat))
        return detections
