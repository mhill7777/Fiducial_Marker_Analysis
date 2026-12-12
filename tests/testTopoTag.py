"""Headless smoke test using the bundled 3×3 TopoTag sample."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.topotag_detector import TopoTagDetector


def main():
    sample = ROOT / "external" / "topotag" / "test" / "data" / "TopoTag_3x3_circle.png"
    detections = TopoTagDetector().detect(str(sample))
    actual = {detection.id for detection in detections}
    expected = {1, 46}
    if actual != expected:
        raise SystemExit(f"Expected TopoTag IDs {sorted(expected)}, got {sorted(actual)}")
    print(f"TopoTag decoded expected sample IDs {sorted(actual)}.")


if __name__ == "__main__":
    main()
