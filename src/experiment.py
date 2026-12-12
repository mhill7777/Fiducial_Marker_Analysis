"""Capture research trials and score the saved camera frames."""

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import datetime, timezone
from itertools import pairwise, product
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from threading import Event
from uuid import uuid4

import cv2
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"


from .apriltag_detector import AprilTagDetector
from .base_detector import CameraCalibration
from .cctag_detector import CCTagDetector
from .pipeline import OpenCVArucoDetector
from .topotag_detector import TopoTagDetector, TopoTagFrameError

ROOT = Path(__file__).resolve().parents[1]
DETECTORS = ("ArUco", "AprilTag", "TopoTag", "CCTag")
GUIDED_TARGETS = {
    "ArUco": {"target_id": 7, "tag_size_cm": 5.0},
    "AprilTag": {"target_id": 7, "tag_size_cm": 5.0},
    "TopoTag": {"target_id": 1, "tag_size_cm": 4.0},
    "CCTag": {"target_id": 0, "tag_size_cm": 5.0, "cctag_rings": 3},  # Outer circle diameter.
}
FINISHES = ("matte", "glossy")
DISTANCES = (15, 40)
LIGHTING_SETUP = {
    "low_light": "Low light (15 lux or less).",
    "indoor_nominal": "Nominal indoor lighting (320 to 360 lux).",
    "shadow": "Directional shadow covering roughly 30% to 50% of the marker.",
    "overexposure": "Direct illumination above 2,000 lux on the marker.",
    "outdoor": "Natural midday outdoor light. Note whether it is sunny or overcast.",
}
LIGHTING = tuple(LIGHTING_SETUP)
GUIDED_OUTPUT = ROOT / "data" / "guided_trials"
FPS = 30
DURATION_S = 5
FRAME_COUNT = FPS * DURATION_S
FRAME_GAP_WARNING_S = 2.5 / FPS


class CaptureQualityError(RuntimeError):
    """A saved recording failed the experiment's capture checks."""


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_calibration(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(data["distortion_coefficients"], dtype=np.float64).ravel()
    size = (int(data["width"]), int(data["height"]))
    if (min(size) <= 0 or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all()):
        raise ValueError("Calibration must include valid dimensions, camera intrinsics, and distortion coefficients.")
    return CameraCalibration(size, matrix, distortion)


def calibrate(args):
    pattern = (args.columns, args.rows)
    if min(pattern) < 3 or not math.isfinite(args.square_mm) or args.square_mm <= 0:
        raise ValueError("Provide at least 3 x 3 inner corners and a positive square size in mm.")

    board = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    board[:, :2] = np.mgrid[:pattern[0], :pattern[1]].T.reshape(-1, 2)
    board *= args.square_mm / 1000
    object_points, image_points = [], []
    image_size = None
    for path in args.images:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read calibration image {path}")
        size = image.shape[::-1]
        if image_size is not None and size != image_size:
            raise ValueError("Calibration images must share one resolution.")
        image_size = size
        found, corners = cv2.findChessboardCornersSB(image, pattern)
        if found:
            object_points.append(board)
            image_points.append(corners)
        else:
            print(f"Chessboard was not found in {path}")
    if len(image_points) < 3:
        raise ValueError("At least three usable views are needed. Use more views at varied angles and positions.")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(object_points, image_points, image_size, None, None)
    write_json(args.output, {
        "width": image_size[0], "height": image_size[1], "camera_matrix": matrix.tolist(),
        "distortion_coefficients": distortion.ravel().tolist(), "rms_reprojection_px": rms,
        "views_used": len(image_points),
    })
    load_calibration(args.output)
    print(f"Calibration saved to {args.output}. RMS reprojection error {rms:.3f} px.")


def show_camera_preview(window, frame, size):
    cv2.imshow(window, cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    key = cv2.pollKey() & 0xFF
    try:
        visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        visible = 0  # The window can disappear while processing the close event.
    if key == 27 or visible < 1:
        raise KeyboardInterrupt
    return key


def run_camera_preview(frames, size, start_recording, stop):
    window = "MarkerPipeline Camera Preview"
    preview_width = min(size[0], 640)
    preview_size = (preview_width, max(1, round(size[1] * preview_width / size[0])))
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setWindowTitle(window, "Camera Preview | Space to record | Esc to pause")
        while not stop.is_set():
            key = show_camera_preview(window, frames[-1], preview_size)
            if key == ord(" ") and not start_recording.is_set():
                cv2.setWindowTitle(window, "Camera Preview | Recording")
                start_recording.set()
            stop.wait(0.1)
    finally:
        with suppress(cv2.error):
            cv2.destroyWindow(window)


def capture_frames(camera_index, size, exposure, *, preview=False, gain=None):
    preview_executor = preview_result = None
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index} using DirectShow.")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        capture.set(cv2.CAP_PROP_FPS, FPS)
        # DirectShow can reopen the stream for size or FPS changes and reset its format.
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        # DirectShow can set manual mode but exposes only the exposure value on readback.
        if not capture.set(cv2.CAP_PROP_EXPOSURE, exposure) or not capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0):
            raise RuntimeError("Camera rejected the requested manual exposure.")
        for _ in range(FPS):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Could not read the camera during warm-up.")

        actual_size = frame.shape[1::-1]
        actual_fps = capture.get(cv2.CAP_PROP_FPS)
        actual_exposure = capture.get(cv2.CAP_PROP_EXPOSURE)
        if actual_size != size:
            raise RuntimeError(f"Camera delivered {actual_size}, expected {size}.")
        if not math.isclose(actual_fps, FPS, abs_tol=0.1):
            print(f"WARNING: Camera reported {actual_fps:g} fps after requesting {FPS} fps.", flush=True)
        if actual_exposure != exposure:
            raise RuntimeError(f"Could not verify manual exposure {exposure}; camera reported {actual_exposure:g}.")

        if gain is not None:
            # DirectShow can reset gain when opening the stream.
            if not capture.set(cv2.CAP_PROP_GAIN, gain):
                raise RuntimeError(f"Camera rejected the requested gain {gain}.")
            for _ in range(FPS):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Could not read the camera after setting gain.")
            print(f"Camera gain requested {gain}, readback {capture.get(cv2.CAP_PROP_GAIN):g}.", flush=True)

        print(
            f"Camera {camera_index} ready at {size[0]}x{size[1]}, "
            f"{FPS} fps requested, fixed exposure {actual_exposure:g}.",
            flush=True,
        )
        if preview:
            # Pass only the newest frame to the preview. A stalled window must not delay camera reads.
            preview_frames = deque([frame], maxlen=1)
            start_recording, stop_preview = Event(), Event()
            preview_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-preview")
            preview_result = preview_executor.submit(run_camera_preview, preview_frames, size, start_recording, stop_preview)
            print("Press Space in the camera preview to record, or Esc to pause.", flush=True)
            while not start_recording.is_set():
                if preview_result.done():
                    preview_result.result()
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Could not read the camera during preview.")
                preview_frames.append(frame)

        gain_before = capture.get(cv2.CAP_PROP_GAIN)
        print(f"Recording {FRAME_COUNT} frames (camera gain {gain_before:g})...", flush=True)
        frames, timestamps = [], []
        start = time.perf_counter()
        for _ in range(FRAME_COUNT):
            ok, frame = capture.read()
            elapsed = time.perf_counter() - start
            if not ok or frame.shape[1::-1] != size:
                break
            frames.append(frame)
            timestamps.append(elapsed)
            if preview_result is not None:
                if preview_result.done():
                    preview_result.result()
                preview_frames.append(frame)
        exposure_verified = capture.get(cv2.CAP_PROP_EXPOSURE) == exposure
        gain_after = capture.get(cv2.CAP_PROP_GAIN)
        print(f"Camera gain before/after recording: {gain_before:g} / {gain_after:g}.", flush=True)
        settings = {
            "backend": capture.getBackendName(), "camera_index": camera_index,
            "width": size[0], "height": size[1], "fps": actual_fps,
            "manual_exposure": actual_exposure, "manual_exposure_set": True,
            "exposure_verified_after_capture": exposure_verified,
            "requested_gain": gain,
            "gain_before_capture": gain_before if math.isfinite(gain_before) else None,
            "gain_after_capture": gain_after if math.isfinite(gain_after) else None,
        }
    finally:
        capture.release()
        if preview_executor is not None:
            stop_preview.set()
            preview_executor.shutdown()

    if not frames:
        raise RuntimeError("The camera did not provide any trial frames.")
    return frames, timestamps, settings


def capture_is_complete(frame_count, exposure_verified):
    return frame_count == FRAME_COUNT and exposure_verified


def saved_capture_is_complete(metadata):
    return capture_is_complete(metadata["captured_frames"], metadata["camera"]["exposure_verified_after_capture"])


def capture_timing(timestamps):
    duration = timestamps[-1] - timestamps[0] + 1 / FPS
    largest_gap = max((end - start for start, end in pairwise(timestamps)), default=0)
    return {
        "estimated_duration_s": duration,
        "largest_frame_gap_s": largest_gap,
        "duration_warning": not math.isclose(duration, DURATION_S, abs_tol=0.25),
        "timing_gap_warning": largest_gap > FRAME_GAP_WARNING_S,
    }


def warn_about_capture_timing(timing):
    if timing["duration_warning"]:
        print(
            f"WARNING: Capture took {timing['estimated_duration_s']:.2f} s "
            f"(expected about {DURATION_S} s at {FPS} fps).",
            flush=True,
        )
    if timing["timing_gap_warning"]:
        print(
            f"WARNING: Largest frame gap was {timing['largest_frame_gap_s'] * 1000:.0f} ms "
            f"(warning threshold {FRAME_GAP_WARNING_S * 1000:.0f} ms).",
            flush=True,
        )


def capture_trial(args):
    if args.target_id < 0 or not math.isfinite(args.lux) or args.lux < 0:
        raise ValueError("Provide a nonnegative marker ID and measured lux.")
    if not math.isfinite(args.ground_truth_cm) or args.ground_truth_cm <= 0:
        raise ValueError("Ground-truth distance must be a positive measurement in centimeters.")
    calibration = load_calibration(args.calibration) if args.calibration else None
    if args.detector != "CCTag":
        if calibration is None or args.tag_size_cm is None:
            raise ValueError("This detector requires --calibration and its measured --tag-size-cm.")
        if not math.isfinite(args.tag_size_cm) or args.tag_size_cm <= 0:
            raise ValueError("Marker feature size must be positive.")

    size = calibration.image_size if calibration else (1280, 720)
    frames, timestamps, settings = capture_frames(
        args.camera_index, size, args.exposure,
        preview=getattr(args, "preview", False), gain=getattr(args, "camera_gain", None),
    )
    timing = capture_timing(timestamps)
    complete = capture_is_complete(len(frames), settings["exposure_verified_after_capture"])

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trial = args.output / f"{args.detector}_{args.finish}_{args.distance_cm}cm_{args.lighting}_{timestamp}_{uuid4().hex[:8]}"
    trial.mkdir(parents=True, exist_ok=False)
    video_path = trial / "capture.avi"
    print(f"Saving {len(frames)} recorded frames...", flush=True)
    writer = cv2.VideoWriter(str(video_path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"FFV1"), FPS, size)
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not open the FFV1 lossless AVI writer.")
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    metadata = {
        "detector": args.detector, "target_id": args.target_id, "finish": args.finish,
        "opencv_version": cv2.__version__,
        "distance_cm": args.distance_cm, "ground_truth_cm": args.ground_truth_cm,
        "lighting": args.lighting, "lux": args.lux, "notes": args.notes,
        "tag_size_cm": args.tag_size_cm, "cctag_rings": args.cctag_rings,
        "target_frames": FRAME_COUNT, "captured_frames": len(frames),
        **timing,
        "host_frame_times_s": timestamps, "capture_complete": complete, "camera": settings,
    }
    if getattr(args, "guided_session", None) is not None:
        metadata["guided_session"] = args.guided_session
    if calibration is not None:
        metadata["calibration"] = {
            "width": size[0], "height": size[1], "camera_matrix": calibration.matrix.tolist(),
            "distortion_coefficients": calibration.distortion.tolist(),
        }

    write_json(trial / "trial.json", metadata)
    print(f"Saved {len(frames)} frames to {trial}", flush=True)
    warn_about_capture_timing(timing)
    if not complete:
        exposure_status = "verified" if settings["exposure_verified_after_capture"] else "verification failed"
        raise CaptureQualityError(
            f"Capture failed quality checks. Got {len(frames)}/{FRAME_COUNT} frames over "
            f"{timing['estimated_duration_s']:.2f} s, exposure {exposure_status}. Repeat this setup."
        )
    print(f"Capture checks passed for all {FRAME_COUNT} frames.", flush=True)
    return trial


def build_detector(metadata):
    name = metadata["detector"]
    if name == "CCTag":
        return CCTagDetector(metadata["cctag_rings"])
    data = metadata["calibration"]
    calibration = CameraCalibration(
        (data["width"], data["height"]), np.array(data["camera_matrix"]),
        np.array(data["distortion_coefficients"]),
    )
    size_m = metadata["tag_size_cm"] / 100
    if name == "ArUco":
        return OpenCVArucoDetector(calibration=calibration, tag_size_m=size_m)
    if name == "AprilTag":
        return AprilTagDetector(tag_size=size_m, calibration=calibration)
    if name == "TopoTag":
        return TopoTagDetector(calibration, size_m)
    raise ValueError(f"Unknown detector {name}.")


def score_pose(values, ground_truth):
    return {
        "pose_frames": len(values),
        "mean_absolute_z_error_cm": statistics.mean(abs(value - ground_truth) for value in values) if values else None,
        "z_jitter_cm": statistics.stdev(values) if len(values) >= 2 else None,
    }


def analyze_trial(trial):
    metadata = json.loads((trial / "trial.json").read_text(encoding="utf-8"))
    if not saved_capture_is_complete(metadata):
        raise ValueError("This capture failed quality checks and cannot be scored as a completed trial.")
    timing = capture_timing(metadata["host_frame_times_s"])
    if not metadata["capture_complete"]:
        warn_about_capture_timing(timing)
    detector = build_detector(metadata)
    target_id, ground_truth = metadata["target_id"], metadata["ground_truth_cm"]
    total_frames = metadata["captured_frames"]
    print(f"Scoring {total_frames} frames for {detector.name} ID {target_id}...", flush=True)
    video = cv2.VideoCapture(str(trial / "capture.avi"))
    decoded_frames = 0
    detector_error_frames = 0
    other_ids = set()
    rows, depths, baseline_depths = [], [], []
    try:
        if not video.isOpened():
            raise RuntimeError("Could not open the saved trial recording.")
        with TemporaryDirectory(prefix="marker-analysis-") as scratch:
            frame_path = str(Path(scratch) / "frame.png")
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                idx = len(rows)
                width, height = metadata["camera"]["width"], metadata["camera"]["height"]
                if idx >= metadata["captured_frames"] or frame.shape[1::-1] != (width, height):
                    raise RuntimeError("Recording does not match its saved frame count or resolution.")
                if not cv2.imwrite(frame_path, frame):
                    raise RuntimeError(f"Could not stage frame {idx} for detection.")
                detector_error = ""
                try:
                    detections = detector.detect(frame_path)
                except TopoTagFrameError as error:
                    detections = []
                    detector_error = str(error)
                    detector_error_frames += 1
                    if detector_error_frames == 1:
                        print(f"WARNING: Detector failed on frame {idx + 1}. {error} Continuing scoring.", flush=True)
                matches = [det for det in detections if det.id == target_id]
                other_ids.update(det.id for det in detections if det.id != target_id)
                decoded_frames += bool(matches)
                match = matches[0] if len(matches) == 1 else None
                z = match.position_xyz[2] * 100 if match and match.position_xyz is not None else None
                baseline_z = match.baseline_z_m * 100 if match and match.baseline_z_m is not None else None
                if z is not None:
                    depths.append(z)
                if baseline_z is not None:
                    baseline_depths.append(baseline_z)
                rows.append({
                    "frame_index": idx, "capture_elapsed_s": metadata["host_frame_times_s"][idx],
                    "expected_id": target_id, "detected": int(bool(matches)), "matching_ids": len(matches),
                    "detector_error": detector_error,
                    "z_cm": z, "ground_truth_z_cm": ground_truth,
                    "absolute_z_error_cm": abs(z - ground_truth) if z is not None else None,
                    "iterative_pnp_z_cm": baseline_z,
                    "iterative_pnp_absolute_z_error_cm": (
                        abs(baseline_z - ground_truth) if baseline_z is not None else None
                    ),
                })
                if len(rows) % FPS == 0 and len(rows) < total_frames:
                    print(
                        f"Scored {len(rows)}/{total_frames} frames. "
                        f"ID {target_id} detected in {decoded_frames} so far.",
                        flush=True,
                    )
    finally:
        video.release()
    if len(rows) != metadata["captured_frames"]:
        raise RuntimeError(f"Decoded {len(rows)} frames, expected {metadata['captured_frames']}.")

    detection_rate = 100 * decoded_frames / len(rows)
    summary = {key: metadata[key] for key in (
        "detector", "target_id", "finish", "distance_cm", "ground_truth_cm", "lighting", "lux",
    )}
    summary.update({
        "total_frames": len(rows), "decoded_frames": decoded_frames,
        "detector_error_frames": detector_error_frames,
        "detection_rate_pct": detection_rate, "passes_95_pct": detection_rate >= 95,
        **timing,
        **score_pose(depths, ground_truth),
    })
    if detector.name in ("ArUco", "AprilTag"):
        summary.update({f"iterative_pnp_{key}": value for key, value in score_pose(baseline_depths, ground_truth).items()})
    with (trial / "frames.csv.tmp").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (trial / "frames.csv.tmp").replace(trial / "frames.csv")
    write_json(trial / "summary.json", summary)
    print(f"{detector.name} ID {target_id}: {decoded_frames}/{total_frames} frames ({detection_rate:.1f}%).")
    if not decoded_frames:
        print(f"WARNING: No frames contained the expected {detector.name} ID {target_id}.")
    elif not summary["passes_95_pct"]:
        print("WARNING: Detection was below the 95% target.")
    else:
        print("Detection check passed (at least 95%).")
    if not summary["passes_95_pct"] and other_ids:
        print(f"Other marker IDs detected: {', '.join(str(marker_id) for marker_id in sorted(other_ids))}.")
    if detector_error_frames:
        print(
            f"WARNING: Detector errors on {detector_error_frames}/{total_frames} frames. "
            "They count as detection failures. See frames.csv for details."
        )
    if decoded_frames and detector.name != "CCTag":
        if depths:
            print(f"Pose estimated in {len(depths)}/{decoded_frames} frames with the expected marker.")
        else:
            print("WARNING: No valid pose estimates for the detected marker.")
    print(f"Metrics saved to {trial / 'summary.json'}.", flush=True)


def prompt_number(label, convert, valid, default=None):
    while True:
        suffix = f" [{default}]" if default is not None else ""
        value = input(f"{label}{suffix}: ").strip()
        try:
            number = default if not value and default is not None else convert(value)
            if valid(number):
                return number
        except ValueError:
            pass
        print("Enter a valid value for this setting.")


def guided_experiment(output, *, preview=True):
    session_path = output / "session.json"
    calibration_path = output / "calibration.json"
    if session_path.is_file():
        session = json.loads(session_path.read_text(encoding="utf-8"))
        load_calibration(calibration_path)
        print(f"Resuming guided experiment in {output}.")
    else:
        print("Guided experiment. Set up your calibrated C920 and printed targets.")
        print("Press Ctrl+C to pause. Finished recordings are saved as you go.")
        default_calibration = ROOT / "data" / "calibration.json"
        source = input(f"C920 calibration JSON [{default_calibration}]: ").strip().strip('"')
        calibration = load_calibration(Path(source) if source else default_calibration)
        camera = prompt_number("C920 camera index", int, lambda value: value >= 0, 2)
        exposure = prompt_number("Fixed DirectShow exposure", int, lambda value: True)
        targets = {
            f"{detector}/{finish}": {"cctag_rings": 4, **GUIDED_TARGETS[detector]}
            for detector in DETECTORS
            for finish in FINISHES
        }
        print("Using the preset marker IDs and sizes for both finishes.")
        output.mkdir(parents=True, exist_ok=True)
        write_json(calibration_path, {
            "width": calibration.image_size[0], "height": calibration.image_size[1],
            "camera_matrix": calibration.matrix.tolist(),
            "distortion_coefficients": calibration.distortion.tolist(),
        })
        session = {"id": uuid4().hex, "camera_index": camera, "exposure": exposure, "targets": targets}
        write_json(session_path, session)

    saved = {}
    for path in sorted(output.glob("*/trial.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if (metadata.get("guided_session") == session["id"] and saved_capture_is_complete(metadata)
                and (path.parent / "capture.avi").is_file()):
            key = tuple(metadata[field] for field in ("lighting", "distance_cm", "finish", "detector"))
            saved[key] = path.parent

    # Keep the lighting fixed while cycling through distances, finishes and targets.
    setups = list(product(LIGHTING, DISTANCES, FINISHES, DETECTORS))
    for number, setup in enumerate(setups, 1):
        lighting, distance, finish, detector = setup
        trial = saved.get(setup)
        if trial is not None:
            if not (trial / "summary.json").is_file():
                print(f"[{number}/{len(setups)}] Scoring saved recording for {detector}, {finish}, {distance} cm, {lighting}.")
                analyze_trial(trial)
            continue

        target = session["targets"][f"{detector}/{finish}"]
        print(f"\n[{number}/{len(setups)}] Set up {detector} ID {target['target_id']} on {finish} at {distance} cm.")
        print(f"Lighting: {LIGHTING_SETUP[lighting]}")
        lux = prompt_number("Measured lux", float, lambda value: math.isfinite(value) and value >= 0)
        ground_truth = prompt_number(
            "Actual tape-measured distance (cm)", float,
            lambda value: math.isfinite(value) and value > 0,
        )
        notes = input("Setup notes (optional): ").strip()
        args = argparse.Namespace(
            **target, detector=detector, finish=finish, distance_cm=distance,
            ground_truth_cm=ground_truth, lighting=lighting, lux=lux, notes=notes,
            camera_index=session["camera_index"],
            exposure=session.get("exposure_by_lighting", {}).get(lighting, session["exposure"]),
            camera_gain=session.get("camera_gain"),
            calibration=calibration_path, output=output, guided_session=session["id"],
            preview=preview,
        )
        action = "open the camera preview" if preview else "record"
        while True:
            input(f"When the target and lighting are ready, press Enter to {action}.")
            try:
                trial = capture_trial(args)
            except CaptureQualityError as error:
                print(error, flush=True)
            else:
                break
        print("Scoring the saved recording...", flush=True)
        analyze_trial(trial)

    from .trial_report import write_report
    write_report(output)
    print(f"Completed all {len(setups)} setups.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    guided = commands.add_parser("guided", help="Walk through the full experiment, or resume a previous session.")
    guided.add_argument("--output", type=Path, default=GUIDED_OUTPUT)
    guided.add_argument("--no-preview", action="store_true", help="Record without opening the camera preview.")
    calibration = commands.add_parser("calibrate", help="Calibrate from chessboard images.")
    calibration.add_argument("--columns", type=int, required=True, help="Inner corner columns.")
    calibration.add_argument("--rows", type=int, required=True, help="Inner corner rows.")
    calibration.add_argument("--square-mm", type=float, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    calibration.add_argument("images", type=Path, nargs="+")

    for command in ("capture", "trial"):
        entry = commands.add_parser(command, help="Save a trial recording" + (" and score it." if command == "trial" else "."))
        entry.add_argument("--detector", choices=DETECTORS, required=True)
        entry.add_argument("--finish", choices=FINISHES, required=True)
        entry.add_argument("--distance-cm", type=int, choices=DISTANCES, required=True)
        entry.add_argument("--ground-truth-cm", type=float, required=True, help="Tape-measured camera-axis distance.")
        entry.add_argument("--lighting", choices=LIGHTING, required=True)
        entry.add_argument("--lux", type=float, required=True)
        entry.add_argument("--target-id", type=int, required=True)
        entry.add_argument("--tag-size-cm", type=float, help="Measured feature span used for metric pose.")
        entry.add_argument("--cctag-rings", type=int, choices=(3, 4), default=4)
        entry.add_argument("--calibration", type=Path)
        entry.add_argument("--camera-index", type=int, default=2)
        entry.add_argument("--exposure", type=int, required=True, help="Fixed DirectShow exposure value.")
        entry.add_argument("--notes", default="")
        entry.add_argument("--preview", action="store_true", help="Show the camera preview before and during recording.")
        entry.add_argument("--output", type=Path, default=ROOT / "data" / "trial_logs")

    analyze = commands.add_parser("analyze", help="Score a saved trial.")
    analyze.add_argument("directory", type=Path)
    report = commands.add_parser("report", help="Combine completed trial results into CSV and plots.")
    report.add_argument("directory", type=Path, nargs="?", default=ROOT / "data" / "trial_logs")
    args = parser.parse_args()
    try:
        if args.command in (None, "guided"):
            guided_experiment(
                getattr(args, "output", GUIDED_OUTPUT), preview=not getattr(args, "no_preview", False),
            )
        elif args.command == "calibrate":
            calibrate(args)
        elif args.command == "analyze":
            analyze_trial(args.directory)
        elif args.command == "report":
            from .trial_report import write_report
            write_report(args.directory)
        else:
            trial = capture_trial(args)
            if args.command == "trial":
                analyze_trial(trial)
    except (KeyboardInterrupt, EOFError):
        parser.exit(130, "\nStopped. Run the same command to resume a guided session.\n")
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error, TimeoutExpired) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
