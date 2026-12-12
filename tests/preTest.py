"""Check the marker experiment before recording research trials."""

import argparse
import sys
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiment import (
    FPS, FRAME_COUNT, capture_frames, capture_is_complete, capture_timing, load_calibration,
    warn_about_capture_timing,
)
from src.pipeline import OpenCVArucoDetector
from testApriltag import main as check_apriltag
from testCCtag import main as check_cctag
from testTopoTag import main as check_topotag


def detect_aruco(detector, frame, image_path):
    if not cv2.imwrite(str(image_path), frame):
        raise RuntimeError("Could not stage an ArUco test frame.")
    return detector.detect(str(image_path))


def check_aruco_and_video(calibration, scratch):
    width, height = calibration.image_size
    size = min(width, height) // 32 * 8
    left, top = (width - size) // 2, (height - size) // 2
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    marker_id = 7
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size)
    frame = np.full((height, width, 3), 255, dtype=np.uint8)
    frame[top:top + size, left:left + size] = marker[:, :, None]

    video_path = str(scratch / "test.avi")
    writer = cv2.VideoWriter(
        video_path, cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"FFV1"), FPS, calibration.image_size,
    )
    try:
        if not writer.isOpened():
            raise RuntimeError("Could not open the experiment's FFV1 video writer.")
        writer.write(frame)
    finally:
        writer.release()

    video = cv2.VideoCapture(video_path)
    try:
        ok, decoded = video.read()
    finally:
        video.release()
    if not ok or not np.array_equal(decoded, frame):
        raise RuntimeError("The FFV1 video frame did not read back losslessly.")

    detector = OpenCVArucoDetector(calibration=calibration)
    results = detect_aruco(detector, decoded, scratch / "frame.png")
    if len(results) != 1 or results[0].id != marker_id or results[0].position_xyz is None:
        raise RuntimeError("Could not decode the generated ArUco marker and estimate its pose.")
    print(f"ArUco decoded test ID {marker_id} with pose from a lossless video frame.", flush=True)


def check_live_camera(args, calibration, scratch):
    print(f"Camera {args.camera_index}, fixed exposure {args.exposure}, {FRAME_COUNT}-frame capture.")
    preview = not args.no_preview
    action = "open the camera preview" if preview else "record"
    input(f"Hold one printed ArUco marker in view in normal room light, then press Enter to {action}. ")
    frames, timestamps, settings = capture_frames(
        args.camera_index, calibration.image_size, args.exposure, preview=preview,
    )
    timing = capture_timing(timestamps)
    warn_about_capture_timing(timing)
    exposure_verified = settings["exposure_verified_after_capture"]
    if not capture_is_complete(len(frames), exposure_verified):
        raise RuntimeError(
            f"Capture failed the experiment's checks: {len(frames)}/{FRAME_COUNT} frames, "
            f"{timing['estimated_duration_s']:.2f} s, exposure verified: {exposure_verified}."
        )
    print(f"Camera passed at {settings['width']}x{settings['height']}, {settings['fps']:g} fps.")

    detector = OpenCVArucoDetector()
    samples = frames[::max(1, FPS // 2)]
    seen = set()
    matched_frames = 0
    for frame in samples:
        ids = {result.id for result in detect_aruco(detector, frame, scratch / "frame.png")}
        seen.update(ids)
        matched_frames += bool(ids) if args.marker_id is None else args.marker_id in ids
    if not matched_frames:
        expected = "an ArUco marker" if args.marker_id is None else f"ArUco ID {args.marker_id}"
        raise RuntimeError(f"Camera passed, but did not see {expected}. IDs detected: {sorted(seen)}.")
    print(f"Live ArUco check passed in {matched_frames}/{len(samples)} sampled frames. IDs: {sorted(seen)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-index", type=int, default=1, help="DirectShow camera index (default: 1).")
    parser.add_argument("--exposure", type=int, default=-6, help="Fixed DirectShow exposure (default: -6).")
    parser.add_argument("--calibration", type=Path, default=ROOT / "data" / "calibration.json")
    parser.add_argument("--marker-id", type=int, help="Expected printed ArUco ID during the live check.")
    parser.add_argument("--no-preview", action="store_true", help="Record without opening the camera preview.")
    parser.add_argument("--offline", action="store_true", help="Check calibration, detectors, and video without the camera.")
    args = parser.parse_args()

    try:
        calibration = load_calibration(args.calibration)
        print(f"Loaded calibration for {calibration.image_size[0]}x{calibration.image_size[1]}.")
        with TemporaryDirectory(prefix="marker-pretest-") as directory:
            scratch = Path(directory)
            check_aruco_and_video(calibration, scratch)
            check_apriltag()
            check_topotag()
            check_cctag()
            if not args.offline:
                check_live_camera(args, calibration, scratch)
        print(f"{'Offline pretest' if args.offline else 'Pretest'} passed.")
    except (EOFError, KeyboardInterrupt):
        parser.exit(130, "\nPretest stopped.\n")
    except (OSError, ValueError, RuntimeError, KeyError, TimeoutExpired, cv2.error) as error:
        parser.exit(1, f"Pretest failed: {error}\n")


if __name__ == "__main__":
    main()
