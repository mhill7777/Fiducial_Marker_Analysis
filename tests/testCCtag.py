"""Headless smoke test using the bundled three-ring CCTag sample."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cctag_detector import CCTagDetector


def main():
    sample = ROOT / "external" / "CCTag" / "sample" / "01.png"
    detections = CCTagDetector(number_of_rings=3).detect(str(sample))
    actual = {detection.id for detection in detections}
    expected = {0, 15, 16, 19, 20}
    if actual != expected:
        raise SystemExit(f"Expected CCTag IDs {sorted(expected)}, got {sorted(actual)}")
    print(f"CCTag decoded expected sample IDs {sorted(actual)}.")


if __name__ == "__main__":
    main()
