"""Produce comparison tables and plots from completed research trials."""

import csv
import json
import math
import statistics
from itertools import product
from pathlib import Path

from .experiment import DETECTORS, DISTANCES, FINISHES, LIGHTING, score_pose
METRICS = (
    ("detection_rate_pct", "Detection rate (%)"),
    ("mean_absolute_z_error_cm", "Mean absolute Z error (cm)"),
    ("z_jitter_cm", "Z jitter (cm)"),
)
COLORS = dict(zip(DETECTORS, ("#1f77b4", "#ab4018", "#267447", "#7943a2")))


def comparison_plot(path, title, rows, x_key, x_label, connect):
    width, height = 640, 785
    left, right = 70, 605
    x_values = [row[x_key] for row in rows]
    x_min, x_max = min(x_values), max(x_values)
    if x_min == x_max:
        margin = max(1, x_min * 0.05)
        x_min, x_max = x_min - margin, x_max + margin

    def x_coord(value):
        return left + (right - left) * (value - x_min) / (x_max - x_min)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#172331">',
        f'<text x="22" y="30" font-size="19">{title}</text>',
    ]
    for index, detector in enumerate(DETECTORS):
        x = 65 + 130 * index
        lines.extend([
            f'<circle cx="{x}" cy="54" r="4" fill="{COLORS[detector]}"/>',
            f'<text x="{x + 9}" y="59">{detector}</text>',
        ])

    for index, (key, label) in enumerate(METRICS):
        top = 99 + 224 * index
        bottom = top + 158
        y_values = [row[key] for row in rows if row[key] is not None]
        y_max = 100 if index == 0 else max([1.0, *y_values])
        lines.append(f'<text x="{left}" y="{top - 12}" font-weight="bold">{label}</text>')
        if not y_values:
            lines.append(f'<text x="{left}" y="{top + 30}">No valid pose measurements</text>')
            continue
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            y = bottom - 158 * fraction
            lines.extend([
                f'<line x1="{left}" x2="{right}" y1="{y}" y2="{y}" stroke="#dce2e9"/>',
                f'<text x="{left - 7}" y="{y + 4}" text-anchor="end">{fraction * y_max:.4g}</text>',
            ])
        ticks = sorted(set(x_values)) if connect else [x_min + (x_max - x_min) * j / 4 for j in range(5)]
        for tick in ticks:
            x = x_coord(tick)
            lines.append(f'<text x="{x:.2f}" y="{bottom + 17}" text-anchor="middle">{tick:.4g}</text>')
        lines.append(f'<text x="{(left + right) / 2}" y="{bottom + 36}" text-anchor="middle">{x_label}</text>')
        for detector in DETECTORS:
            by_x = {}
            for row in rows:
                if row["detector"] == detector and row[key] is not None:
                    by_x.setdefault(row[x_key], []).append(row[key])
            points = []
            for value, measurements in sorted(by_x.items()):
                values = [statistics.mean(measurements)] if connect else measurements
                for measurement in values:
                    points.append((x_coord(value), bottom - 158 * measurement / y_max))
            color = COLORS[detector]
            if connect and len(points) > 1:
                coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
                lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
            lines.extend(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"/>' for x, y in points)

    lines.append("</g></svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def correct_ground_truth(row, frames_path, distance, reason):
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError(f"Invalid corrected distance for {row['trial']}.")
    row["original_ground_truth_cm"] = row["ground_truth_cm"]
    row["ground_truth_cm"] = distance
    row["ground_truth_correction_reason"] = reason

    depths, baseline_depths = [], []
    with frames_path.open(encoding="utf-8", newline="") as stream:
        for frame in csv.DictReader(stream):
            if frame["z_cm"]:
                depths.append(float(frame["z_cm"]))
            if frame.get("iterative_pnp_z_cm"):
                baseline_depths.append(float(frame["iterative_pnp_z_cm"]))
    row.update(score_pose(depths, distance))
    if "iterative_pnp_pose_frames" in row:
        row.update({f"iterative_pnp_{key}": value for key, value in score_pose(baseline_depths, distance).items()})


def write_report(directory: Path):
    correction_path = directory / "distance_corrections.json"
    corrections, reason = {}, ""
    if correction_path.is_file():
        correction_data = json.loads(correction_path.read_text(encoding="utf-8"))
        corrections = correction_data["ground_truth_cm_by_trial"]
        reason = correction_data["reason"]
    pending_corrections = set(corrections)
    rows = []
    for source in sorted(directory.glob("*/summary.json")):
        summary = json.loads(source.read_text(encoding="utf-8"))
        if summary["distance_cm"] in DISTANCES:
            row = {"trial": source.parent.name, **summary}
            trial_path = source.with_name("trial.json")
            if trial_path.is_file():
                metadata = json.loads(trial_path.read_text(encoding="utf-8"))
                row["manual_exposure"] = metadata.get("camera", {}).get("manual_exposure")
            if row["trial"] in corrections:
                correct_ground_truth(row, source.with_name("frames.csv"), corrections[row["trial"]], reason)
                pending_corrections.remove(row["trial"])
            rows.append(row)
    if pending_corrections:
        raise ValueError(f"Distance corrections have no completed trial: {', '.join(sorted(pending_corrections))}.")
    if not rows:
        raise ValueError(f"No completed trial summaries found in {directory}.")

    output = directory / "report"
    output.mkdir(exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "trials.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    counts = {}
    for row in rows:
        condition = (row["detector"], row["finish"], row["distance_cm"], row["lighting"])
        counts[condition] = counts.get(condition, 0) + 1
    configs = list(product(DETECTORS, FINISHES, DISTANCES, LIGHTING))
    with (output / "coverage.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["detector", "finish", "distance_cm", "lighting", "completed_trials"])
        writer.writerows([*condition, counts.get(condition, 0)] for condition in configs)

    for finish, lighting in product(FINISHES, LIGHTING):
        group = [row for row in rows if row["finish"] == finish and row["lighting"] == lighting]
        if group:
            comparison_plot(output / f"distance_{finish}_{lighting}.svg",
                            f"{finish.title()} / {lighting.replace('_', ' ')}",
                            group, "ground_truth_cm", "Ground-truth distance (cm)", True)
    measured_distances = sorted({row["ground_truth_cm"] for row in rows})
    for finish, distance in product(FINISHES, measured_distances):
        group = [row for row in rows if row["finish"] == finish and row["ground_truth_cm"] == distance]
        if group:
            comparison_plot(output / f"lux_{finish}_{distance:g}cm.svg",
                            f"{finish.title()} / {distance:g} cm / all lighting scenarios",
                            group, "lux", "Measured illuminance (lux)", False)
    print(f"Report saved to {output}. {len(counts)}/{len(configs)} configurations have completed trials.")
