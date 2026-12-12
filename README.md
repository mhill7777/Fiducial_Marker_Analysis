# Fiducial Marker Analysis

This project compares ArUco, AprilTag, TopoTag, and CCTag across five lighting conditions, two print finishes, and two nominal distances. It measures expected-ID detection, axial depth error, and within-trial depth jitter.

A fresh checkout starts with an empty `data/` folder. Calibrate your camera and run the guided experiment to collect your own measurements. Git ignores captured data and generated results by default.

## Install the Python dependencies

Use Python 3.11 on Windows. Run the commands below from the repository root in PowerShell.

```powershell
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Build the native detectors

ArUco and AprilTag use the Python dependencies above. CCTag and TopoTag require Windows native executables. Install CMake and Visual Studio with the Desktop development with C++ workload. Initialize the pinned upstream dependencies.

```powershell
git submodule update --init --recursive
```

Build [CCTag](https://github.com/alicevision/CCTag) for x64. With a bootstrapped vcpkg checkout and `VCPKG_ROOT` set to its path, configure the CPU build and build the `detection` target.

```powershell
cmake -S .\external\CCTag -B .\external\CCTag\build -A x64 "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows -DCCTAG_WITH_CUDA=OFF -DCCTAG_BUILD_APPS=ON -DCCTAG_BUILD_TESTS=OFF
cmake --build .\external\CCTag\build --config Release --target detection
```

The Python wrapper loads `external/CCTag/build/Windows-AMD64/Release/detection.exe`. Keep the dependent DLLs alongside it. See the [upstream installation guide](https://github.com/alicevision/CCTag/blob/71021443af3f7946e8e9025a37634b57e7aad77d/INSTALL.md) for dependency details.

Build [TopoTag](https://github.com/herohuyongtao/topotag) for Win32. Apply the minimum CMake version patch once per checkout.

```powershell
git -C external/topotag apply ../topotag-cmake.patch
cmake -S .\external\topotag -B .\external\topotag\build -A Win32
cmake --build .\external\topotag\build --config Release
Copy-Item .\external\topotag\bin\*.dll .\external\topotag\build\Release\
```

The Python wrapper expects `external/topotag/build/Release/TopoTag.exe`. The upstream TopoTag library is for research use and has its own terms.

## Calibrate and collect your own trials

Print the [calibration checkerboard](tests/C920_Calibration_Checkerboard_Letter.pdf) at actual size. It has 9 by 6 inner corners and nominally 20 mm squares. Create a calibration photo folder.

```powershell
New-Item -ItemType Directory -Force .\data\calibration_images
```

Take checkerboard photos with the same camera, resolution, and focus you will use to record trials. Save the photos as PNGs in `data/calibration_images/`. Use at least three usable views and vary the checkerboard angle and position in the frame. Measure the printed square size and substitute it for `20` if needed.

```powershell
$checkerboardImages = (Get-ChildItem .\data\calibration_images\*.png).FullName
.\venv\Scripts\python.exe -m src.experiment calibrate --columns 9 --rows 6 --square-mm 20 --output .\data\calibration.json $checkerboardImages
.\venv\Scripts\python.exe .\tests\preTest.py --offline
```

Print the [marker targets](tests/MarkerPipeline_Print_Markers.pdf) at actual size on matte and glossy paper. To identify your camera index, run `.\venv\Scripts\python.exe .\tests\camTest.py`. Start the guided experiment.

```powershell
.\venv\Scripts\python.exe -m src.experiment guided
```

Press Enter at the calibration prompt to use `data/calibration.json`. Enter the camera index and a fixed manual exposure. For each setup, enter the measured illuminance and tape-measured distance. Press Space in the preview to record 150 frames. The session creates `data/guided_trials/` and saves each recording, its metadata, its per-frame CSV, and its summary as you go. Press Esc in the preview or Ctrl+C in the terminal to pause. Rerun the same command to resume.

## Generate results

The guided session writes its report after the last setup. Run the report command explicitly to rebuild it or summarize a partial session after at least one trial has been scored.

```powershell
.\venv\Scripts\python.exe -m src.experiment report .\data\guided_trials
.\venv\Scripts\python.exe .\tests\export_experiment_results.py
```

The report goes to `data/guided_trials/report/`. The Excel workbook, figures PDF, and PNGs go to `tests/experiment_results/`. For a custom session directory, pass `--output` to `guided`, use that directory as the argument to `report`, and pass it as `--trials-dir` to the exporter.

The [LaTeX paper](tests/main.tex) and [Word write-up](tests/Research_Methods_and_Results_Revised.docx) describe the original study and its methodology.
