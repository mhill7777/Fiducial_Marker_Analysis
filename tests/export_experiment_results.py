"""Build an Excel worksheet and printable charts from scored marker trials."""

import argparse
import csv
import json
import math
import statistics
import sys
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.worksheet.table import Table, TableStyleInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiment import DETECTORS, DISTANCES, FINISHES, LIGHTING
from src.trial_report import COLORS

LIGHT_LABELS = dict(zip(LIGHTING, ("Low light", "Indoor", "Shadow", "Overexposure", "Outdoor")))
LIGHT_COLORS = dict(zip(LIGHTING, ("#3949ab", "#35825a", "#8246a0", "#bf5019", "#1178a3")))
POSE_DETECTORS = tuple(detector for detector in DETECTORS if detector != "CCTag")
SHARED_COLUMNS = (
    ("setup", "Setup"), ("detector", "Detector"), ("finish", "Finish"), ("lighting", "Lighting"),
    ("distance_cm", "Nominal distance (cm)"), ("ground_truth_cm", "Reported distance (cm)"), ("lux", "Measured lux"),
)
TRIAL_COLUMNS = SHARED_COLUMNS + (
    ("detection_rate_pct", "Detection rate (%)"), ("passes_95_pct", "Reached 95%"),
    ("decoded_frames", "Detected frames"), ("total_frames", "Total frames"),
    ("pose_frames", "Pose frames"), ("mean_absolute_z_error_cm", "Mean absolute Z error (cm)"),
    ("mean_estimated_z_cm", "Mean estimated Z (cm)"), ("z_jitter_cm", "Z jitter (cm)"),
    ("iterative_pnp_pose_frames", "Iterative PnP pose frames"),
    ("iterative_pnp_mean_absolute_z_error_cm", "Iterative PnP mean abs. Z error (cm)"),
    ("iterative_pnp_z_jitter_cm", "Iterative PnP Z jitter (cm)"),
    ("target_id", "Expected ID"), ("tag_size_cm", "Marker feature size (cm)"), ("cctag_rings", "CCTag rings"),
    ("manual_exposure", "Exposure"), ("requested_gain", "Requested gain"),
    ("gain_before_capture", "Gain before"), ("gain_after_capture", "Gain after"),
    ("exposure_verified_after_capture", "Exposure verified"), ("camera_index", "Camera index"),
    ("backend", "Camera backend"), ("width", "Frame width"), ("height", "Frame height"), ("fps", "Reported fps"),
    ("estimated_duration_s", "Capture duration (s)"), ("largest_frame_gap_s", "Largest frame gap (s)"),
    ("duration_warning", "Duration warning"), ("timing_gap_warning", "Frame gap warning"),
    ("detector_error_frames", "Detector error frames"), ("original_ground_truth_cm", "Original distance if corrected (cm)"),
    ("ground_truth_correction_reason", "Distance correction reason"), ("notes", "Setup notes"),
    ("opencv_version", "OpenCV version"), ("trial", "Trial folder"),
)
FRAME_COLUMNS = SHARED_COLUMNS + (
    ("frame_index", "Frame index (zero-based)"), ("capture_elapsed_s", "Capture time (s)"),
    ("expected_id", "Expected ID"), ("detected", "Detected"), ("matching_ids", "Matching IDs"),
    ("z_cm", "Estimated Z (cm)"), ("reported_absolute_z_error_cm", "Reported absolute Z error (cm)"),
    ("iterative_pnp_z_cm", "Iterative PnP Z (cm)"),
    ("reported_iterative_pnp_error_cm", "Reported iterative PnP Z error (cm)"),
    ("ground_truth_z_cm", "Distance at capture (cm)"), ("absolute_z_error_cm", "Original absolute Z error (cm)"),
    ("iterative_pnp_absolute_z_error_cm", "Original iterative PnP Z error (cm)"),
    ("detector_error", "Detector error"), ("trial", "Trial folder"),
)


def cell_value(text):
    if text in (None, ""):
        return None
    if text in ("True", "False"):
        return text == "True"
    try:
        return int(text)
    except ValueError:
        try:
            number = float(text)
        except ValueError:
            return text
        return number if math.isfinite(number) else text


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{key: cell_value(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def load_data(directory):
    setups = {
        setup: index for index, setup in enumerate(product(LIGHTING, DISTANCES, FINISHES, DETECTORS), 1)
    }
    trials = read_csv(directory / "report" / "trials.csv")
    if not trials:
        raise ValueError("The scored trials CSV is empty.")
    for trial in trials:
        key = tuple(trial[field] for field in ("lighting", "distance_cm", "finish", "detector"))
        trial["setup"] = setups[key]
    trials.sort(key=lambda trial: trial["setup"])

    frames = []
    for trial in trials:
        folder = directory / trial["trial"]
        metadata = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
        trial.update(metadata["camera"])
        trial.update({key: metadata.get(key) for key in ("notes", "tag_size_cm", "opencv_version")})
        trial["cctag_rings"] = metadata["cctag_rings"] if trial["detector"] == "CCTag" else None
        recorded_frames = read_csv(folder / "frames.csv")
        if len(recorded_frames) != trial["total_frames"]:
            raise ValueError(f"Frame count mismatch for {trial['trial']}.")
        distance = trial["ground_truth_cm"]
        depths = []
        for frame in recorded_frames:
            frame.update({key: trial[key] for key, _ in SHARED_COLUMNS})
            frame["trial"] = trial["trial"]
            z, baseline = frame["z_cm"], frame["iterative_pnp_z_cm"]
            if z is not None:
                depths.append(z)
            frame["reported_absolute_z_error_cm"] = abs(z - distance) if z is not None else None
            frame["reported_iterative_pnp_error_cm"] = abs(baseline - distance) if baseline is not None else None
        trial["mean_estimated_z_cm"] = statistics.mean(depths) if depths else None
        frames.extend(recorded_frames)
    return trials, frames


def add_table(sheet, first_row, name, columns, rows):
    for index, (_, label) in enumerate(columns, 1):
        sheet.cell(first_row, index, label)
    for row_number, row in enumerate(rows, first_row + 1):
        for column, (key, _) in enumerate(columns, 1):
            value = row.get(key)
            cell = sheet.cell(row_number, column, value)
            if isinstance(value, str):
                cell.data_type = "s"
            if isinstance(value, float):
                cell.number_format = "0.0000" if key.endswith("_s") else "0.00"
    ref = f"A{first_row}:{get_column_letter(len(columns))}{first_row + len(rows)}"
    table = Table(displayName=name, ref=ref)
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    sheet.add_table(table)


def write_workbook(path, trials, frames):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Experiment Data"
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "C5"
    sheet["A1"] = "MarkerPipeline experiment results"
    sheet["A1"].font = Font(size=19, bold=True, color="172331")
    sheet.merge_cells("A1:H1")
    sheet.row_dimensions[1].height = 29
    sheet["A2"] = f"{len(trials):,} scored trials and {len(frames):,} frame records"
    sheet.merge_cells("A2:H2")

    trial_header = 6
    frame_title = trial_header + len(trials) + 4
    for address, text, destination in (
        ("A4", "Trial summaries", f"A{trial_header}"),
        ("D4", "Frame records", f"A{frame_title}"),
    ):
        cell = sheet[address]
        cell.value = text
        cell.hyperlink = Hyperlink(ref=address, location=f"'Experiment Data'!{destination}")
        cell.style = "Hyperlink"
    sheet.merge_cells("D4:E4")
    sheet.cell(frame_title, 1, "Per-frame records")
    sheet.cell(frame_title, 1).font = Font(size=16, bold=True, color="172331")
    sheet.merge_cells(start_row=frame_title, start_column=1, end_row=frame_title, end_column=5)
    span = f"A{frame_title + 1}:K{frame_title + 1}"
    sheet.merge_cells(span)
    sheet.cell(frame_title + 1, 1, "Reported errors use the final ground truth. Original columns retain what was recorded at capture.")
    add_table(sheet, trial_header, "TrialSummaries", TRIAL_COLUMNS, trials)
    add_table(sheet, frame_title + 2, "FrameRecords", FRAME_COLUMNS, frames)
    for column, (_, label) in enumerate(TRIAL_COLUMNS, 1):
        frame_label = FRAME_COLUMNS[column - 1][1] if column <= len(FRAME_COLUMNS) else ""
        width = min(38, max(13, len(label) + 3, len(frame_label) + 3))
        if TRIAL_COLUMNS[column - 1][0] in ("trial", "ground_truth_correction_reason", "notes"):
            width = 58
        letter = get_column_letter(column)
        sheet.column_dimensions[letter].width = width
        for header in (trial_header, frame_title + 2):
            sheet.cell(header, column).alignment = Alignment(vertical="center", wrap_text=True)
    sheet.row_dimensions[trial_header].height = 31
    sheet.row_dimensions[frame_title + 2].height = 31
    sheet["A4"].fill = PatternFill("solid", fgColor="E6F1F7")
    sheet["D4"].fill = PatternFill("solid", fgColor="E6F1F7")
    workbook.save(path)


def detection_heatmap(trials):
    groups = {}
    for row in trials:
        groups.setdefault((row["lighting"], row["distance_cm"], row["finish"]), []).append(row)
    order = sorted(groups, key=lambda key: (LIGHTING.index(key[0]),
                   statistics.median(row["ground_truth_cm"] for row in groups[key]), FINISHES.index(key[2])))
    values, labels = [], []
    for light, nominal, finish in order:
        group = groups[(light, nominal, finish)]
        distances = [row["ground_truth_cm"] for row in group]
        low, high = min(distances), max(distances)
        distance = f"{low:g}" if low == high else f"{low:g}–{high:g}"
        labels.append(f"{LIGHT_LABELS[light]}  /  {finish}  /  {distance} cm")
        values.append([
            statistics.mean(scores) if (scores := [row["detection_rate_pct"] for row in group if row["detector"] == detector])
            else np.nan for detector in DETECTORS
        ])
    matrix = np.array(values)
    fig, ax = plt.subplots(figsize=(9.4, 10.2), layout="constrained")
    heat = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set(xticks=range(len(DETECTORS)), xticklabels=DETECTORS, yticks=range(len(labels)), yticklabels=labels)
    ax.tick_params(length=0, top=True, labeltop=True, bottom=False, labelbottom=False)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.1f}%" if np.isfinite(value) else "—", ha="center", va="center",
                    color="white" if value >= 58 else "#172331", fontsize=9)
        if i and order[i][0] != order[i - 1][0]:
            ax.axhline(i - 0.5, color="white", linewidth=2)
    fig.colorbar(heat, ax=ax, label="Expected ID detected (%)", shrink=0.6)
    fig.suptitle("Detection rates by setup", fontsize=17, fontweight="bold")
    return fig


def lighting_legend(include_finish=False):
    handles = [Line2D([], [], marker="o", linestyle="none", color=LIGHT_COLORS[light],
                      label=LIGHT_LABELS[light]) for light in LIGHTING]
    if include_finish:
        handles.extend(Line2D([], [], marker=marker, linestyle="none", color="#475569", label=finish)
                       for marker, finish in (("o", "Matte"), ("^", "Glossy")))
    return handles


def detection_by_lux(trials):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.3), sharex=True, sharey=True, layout="constrained")
    for ax, detector in zip(axes.flat, DETECTORS):
        for row in trials:
            if row["detector"] == detector:
                ax.scatter(row["lux"], row["detection_rate_pct"], color=LIGHT_COLORS[row["lighting"]],
                           marker="o" if row["finish"] == "matte" else "^", edgecolors="white", linewidths=0.6, s=52)
        ax.axhline(95, color="#64748b", linestyle="--", linewidth=1)
        ax.set(title=detector, xscale="symlog", ylim=(-4, 104))
        ax.grid(alpha=0.22)
    handles = lighting_legend(include_finish=True)
    handles.append(Line2D([], [], linestyle="--", color="#64748b", label="95% target"))
    for ax in axes[-1]:
        ax.set_xlabel("Measured illuminance (lux)")
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    fig.supylabel("Expected ID detected (%)")
    fig.suptitle("Detection across light levels", fontsize=17, fontweight="bold")
    return fig


def pose_by_lighting(trials, metric, title, ylabel):
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.5), sharey=True, layout="constrained")
    for ax, detector in zip(axes, POSE_DETECTORS):
        for index, light in enumerate(LIGHTING):
            values = [row[metric] for row in trials if row["detector"] == detector and row["lighting"] == light
                      and row[metric] is not None]
            if values:
                offsets = np.linspace(-0.18, 0.18, len(values)) if len(values) > 1 else (0,)
                for offset, value in zip(offsets, values):
                    ax.scatter(index + offset, value, s=43, color=COLORS[detector], edgecolors="white", linewidths=0.6)
                ax.hlines(statistics.median(values), index - 0.25, index + 0.25, color="#172331", linewidth=1.6)
        ax.set(title=detector, xticks=range(len(LIGHTING)), xticklabels=[LIGHT_LABELS[light] for light in LIGHTING], xlim=(-0.5, 4.5))
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.22)
    fig.supylabel(ylabel)
    fig.suptitle(title, fontsize=17, fontweight="bold")
    fig.legend(handles=[Line2D([], [], color="#172331", label="Median of trials with pose estimates")],
               loc="outside lower center")
    return fig


def measured_vs_estimated(trials):
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.3), sharex=True, sharey=True, layout="constrained")
    eligible = [row for row in trials if row["mean_estimated_z_cm"] is not None]
    values = [value for row in eligible for value in (row["ground_truth_cm"], row["mean_estimated_z_cm"])]
    low, high = (min(values), max(values)) if values else (0, 40)
    margin = max(1, 0.07 * (high - low))
    for ax, detector in zip(axes, POSE_DETECTORS):
        ax.plot([low - margin, high + margin], [low - margin, high + margin], "--", color="#64748b", linewidth=1)
        for row in eligible:
            if row["detector"] == detector:
                ax.errorbar(row["ground_truth_cm"], row["mean_estimated_z_cm"], yerr=row["z_jitter_cm"],
                            color=LIGHT_COLORS[row["lighting"]], fmt="o", markersize=4.5, capsize=2)
        ax.set(title=detector, xlim=(low - margin, high + margin))
        ax.grid(alpha=0.22)
    axes[1].set_xlabel("Ground-truth distance (cm)")
    handles = lighting_legend()
    handles.append(Line2D([], [], linestyle="--", color="#64748b", label="Exact agreement"))
    fig.legend(handles=handles, loc="outside lower center", ncols=6, title="Error bars show within-trial standard deviation")
    fig.supylabel("Mean estimated depth (cm)")
    fig.suptitle("Measured distance versus estimated depth", fontsize=17, fontweight="bold")
    return fig


def pose_solver_comparison(trials):
    fig, ax = plt.subplots(figsize=(7.7, 6.2), layout="constrained")
    pairs = [(row["detector"], row["iterative_pnp_mean_absolute_z_error_cm"], row["mean_absolute_z_error_cm"])
             for row in trials if row["mean_absolute_z_error_cm"] is not None
             and row.get("iterative_pnp_mean_absolute_z_error_cm") is not None]
    limit = 1.08 * max([1, *(value for _, x, y in pairs for value in (x, y))])
    ax.plot([0, limit], [0, limit], color="#64748b", linestyle="--", label="Equal Z error")
    for name in ("ArUco", "AprilTag"):
        points = [(x, y) for detector, x, y in pairs if detector == name]
        if points:
            x, y = zip(*points)
            ax.scatter(x, y, color=COLORS[name], label=name, edgecolors="white", linewidths=0.6, s=48)
    ax.set(xlabel="Iterative PnP mean absolute Z error (cm)", ylabel="Primary solver mean absolute Z error (cm)",
           xlim=(0, limit), ylim=(0, limit), aspect="equal")
    ax.grid(alpha=0.22)
    ax.legend()
    fig.suptitle("Pose solver comparison", fontsize=17, fontweight="bold")
    return fig


def write_charts(output, trials):
    charts = (
        ("01_detection_heatmap", lambda: detection_heatmap(trials)),
        ("02_detection_by_lux", lambda: detection_by_lux(trials)),
        ("03_z_error_by_lighting", lambda: pose_by_lighting(trials, "mean_absolute_z_error_cm", "Depth error by lighting", "Mean absolute Z error (cm)")),
        ("04_z_jitter_by_lighting", lambda: pose_by_lighting(trials, "z_jitter_cm", "Depth jitter by lighting", "Z jitter (cm)")),
        ("05_measured_vs_estimated_depth", lambda: measured_vs_estimated(trials)),
        ("06_pose_solver_comparison", lambda: pose_solver_comparison(trials)),
    )
    folder = output / "graphs"
    folder.mkdir(exist_ok=True)
    with PdfPages(output / "experiment_graphs.pdf", metadata={"Title": "MarkerPipeline experiment graphs"}) as pdf:
        for filename, draw in charts:
            fig = draw()
            fig.savefig(folder / f"{filename}.png", dpi=180)
            pdf.savefig(fig)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials-dir", type=Path, default=ROOT / "data" / "guided_trials")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "experiment_results")
    args = parser.parse_args()
    try:
        trials, frames = load_data(args.trials_dir)
        args.output.mkdir(parents=True, exist_ok=True)
        write_workbook(args.output / "experiment_data.xlsx", trials, frames)
        write_charts(args.output, trials)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not export results: {error}\n")
    print(f"Exported {len(trials)} trials and {len(frames)} frame records to {args.output.resolve()}.")


if __name__ == "__main__":
    main()
