# Fiducial Marker Analysis

This project compares ArUco, AprilTag, TopoTag, and CCTag across five lighting conditions, two print finishes, and two nominal distances. The final dataset contains 80 scored trials and 12,000 frames captured with a calibrated Logitech C920. The analysis measures expected-ID detection, axial depth error, and within-trial depth jitter.

## Results

| Marker | Expected-ID detection | Trials meeting 95% detection | Trials with depth | Median trial depth MAE |
| --- | ---: | ---: | ---: | ---: |
| ArUco | 80.0% | 16/20 | 16/20 | 1.64 cm |
| AprilTag | 89.8% | 18/20 | 19/20 | 1.54 cm |
| TopoTag | 63.5% | 0/20 | 15/20 | 0.76 cm |
| CCTag | 37.4% | 7/20 | — | — |

AprilTag was the only system to detect its target at 2 lux. TopoTag's median depth error was calculated from the trials in which it returned valid estimates. Each system's depth median uses its own set of valid trials. The CCTag wrapper provides an ID and image center, so its results cover detection.

## Paper and data

- [LaTeX paper](tests/main.tex) and [revised Word write-up](tests/Research_Methods_and_Results_Revised.docx)
- [Excel workbook](tests/experiment_results/experiment_data.xlsx), [figures PDF](tests/experiment_results/experiment_graphs.pdf), and [individual figures](tests/experiment_results/graphs)
- [Trial summary CSV](data/guided_trials/report/trials.csv), [setup coverage](data/guided_trials/report/coverage.csv), and [per-trial frame CSVs and metadata](data/guided_trials)
- [Printable markers](tests/MarkerPipeline_Print_Markers.pdf), [checkerboard](tests/C920_Calibration_Checkerboard_Letter.pdf), and [camera calibration](data/calibration.json)

The paper file can be pasted into Overleaf as `main.tex`. Upload the individual figure PNGs alongside it to include the plots. Per-frame detection and depth measurements are stored in each trial's `frames.csv`. Raw trial recordings are kept locally. The scored trial list in `report/trials.csv` identifies which captures contributed to the reported results.

## Reproduce the analysis

Use Python 3.11 on Windows. Run these PowerShell commands from the repository root.

```powershell
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m src.experiment report .\data\guided_trials
.\venv\Scripts\python.exe .\tests\export_experiment_results.py --output .\reproduced_results
```

The report command rebuilds the trial tables and plots. The export command uses the saved frame measurements and trial metadata to rebuild the Excel workbook and figure files. Both commands work with the data in the repository.

## Build the native detectors and run new trials

ArUco and AprilTag use the Python dependencies above. CCTag and TopoTag require Windows native executables. Install CMake and Visual Studio with the Desktop development with C++ workload. Initialize the pinned upstream dependencies from the repository root.

```powershell
git submodule update --init --recursive
```

Build [CCTag](https://github.com/alicevision/CCTag) for x64. With a bootstrapped vcpkg checkout and `VCPKG_ROOT` set to its path, configure the CPU build and build the `detection` target.

```powershell
cmake -S .\external\CCTag -B .\external\CCTag\build -A x64 "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows -DCCTAG_WITH_CUDA=OFF -DCCTAG_BUILD_APPS=ON -DCCTAG_BUILD_TESTS=OFF
cmake --build .\external\CCTag\build --config Release --target detection
```

The Python wrapper loads `external/CCTag/build/Windows-AMD64/Release/detection.exe`. Keep the dependent DLLs alongside it. See the [upstream installation guide](https://github.com/alicevision/CCTag/blob/71021443af3f7946e8e9025a37634b57e7aad77d/INSTALL.md) for dependency details.

Build [TopoTag](https://github.com/herohuyongtao/topotag) for Win32. The patch updates the minimum CMake version used by the upstream demo. Apply it once per checkout.

```powershell
git -C external/topotag apply ../topotag-cmake.patch
cmake -S .\external\topotag -B .\external\topotag\build -A Win32
cmake --build .\external\topotag\build --config Release
Copy-Item .\external\topotag\bin\*.dll .\external\topotag\build\Release\
```

The Python wrapper expects `external/topotag/build/Release/TopoTag.exe`. The upstream TopoTag library is for research use and has its own terms.

Use the bundled calibration for the study camera or calibrate your own camera from checkerboard photos. The example below reproduces the calibration procedure with the project images and writes to a separate file.

```powershell
$checkerboardImages = (Get-ChildItem .\data\calibration_images\*.png).FullName
.\venv\Scripts\python.exe -m src.experiment calibrate --columns 9 --rows 6 --square-mm 25 --output .\data\calibration_check.json $checkerboardImages
.\venv\Scripts\python.exe .\tests\preTest.py --offline
.\venv\Scripts\python.exe -m src.experiment guided --output .\data\new_trials
```

The guided session prompts for the camera index, exposure, lighting, target distance, and measured lux. Print the targets at actual size, enter the tape-measured distance, and save 150 frames per setup. Press Esc in the preview or Ctrl+C in the terminal to pause. Rerun the same command to resume. To analyze a new session, pass its directory to `report` and use `--trials-dir` when exporting.

See [the paper](tests/main.tex) for the full methodology, distance corrections, exposure and gain changes, and limitations.
