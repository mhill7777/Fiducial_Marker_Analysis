import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List

try:
    from .base_detector import BaseDetector, MarkerDetection
except ImportError:
    from base_detector import BaseDetector, MarkerDetection


class CCTagDetector(BaseDetector):
    def __init__(self, number_of_rings=4):
        super().__init__("CCTag")
        self.exe_path = (
            Path(__file__).resolve().parents[1] / "external" / "CCTag" / "build"
            / "Windows-AMD64" / "Release" / "detection.exe"
        )
        self.number_of_rings = number_of_rings

    def detect(self, image_path: str) -> List[MarkerDetection]:
        source = Path(image_path).resolve(strict=True)
        with TemporaryDirectory(prefix="cctag-") as scratch:
            work_dir = Path(scratch)
            frames = work_dir / "frames"
            frames.mkdir()
            shutil.copyfile(source, frames / f"input{source.suffix.lower()}")
            # Directory mode runs without opening the native single-image preview.
            result = subprocess.run(
                [str(self.exe_path), "-i", str(frames), "-n", str(self.number_of_rings)],
                cwd=work_dir, capture_output=True, text=True, errors="replace", timeout=30,
            )
            if result.returncode:
                raise RuntimeError(f"CCTag exited with {result.returncode}: {result.stderr.strip() or result.stdout.strip()}")

            output = result.stderr
            if not re.search(r"^#frame \d+[ \t]*$", output, re.MULTILINE):
                output = (frames / f"cctag{self.number_of_rings}CC.out").read_text(
                    encoding="utf-8", errors="replace"
                )
            count = re.search(r"^#frame \d+[ \t]*\nDetected (\d+) candidates[ \t]*$", output, re.MULTILINE)
            if count is None:
                raise RuntimeError("CCTag did not return a complete result for the input frame.")
            records = output[count.end():].splitlines()
            records = [record for record in records if record.strip()][:int(count[1])]
            if len(records) != int(count[1]):
                raise RuntimeError("CCTag returned fewer records than reported.")
            detections = []
            for record in records:
                try:
                    x, y, marker_id, status = record.split()
                    center = [float(x), float(y)]
                    marker_id, status = int(marker_id), int(status)
                except ValueError as exc:
                    raise RuntimeError(f"Invalid CCTag candidate record: {record}") from exc
                if status == 1 and marker_id >= 0:
                    detections.append(MarkerDetection(id=marker_id, center_xy=center))
            return detections
