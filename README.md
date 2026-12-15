# Nozzle Analysis

Python tools and Jupyter notebooks for processing nozzle interferometry data. The repository reads camera data stored in HDF5 files, identifies reference/experiment image pairs, extracts phase maps using Fourier filtering and phase unwrapping, and derives nozzle depth and gas-density profiles.

> **Status:** This project is research-oriented and is currently driven primarily through the notebooks in `notebooks/`. APIs and processing parameters may change as the analysis develops.

## Repository layout

```text
.
├── config.py                         # Data-directory configuration
├── notebooks/
│   ├── nozzle_142.ipynb              # Slit-analysis workflow
│   ├── nozzle_153.ipynb              # Notebook analysis workflow
│   ├── nozzle_155.ipynb              # Notebook analysis workflow
│   └── nozzle_153_3D.ipynb           # 3D phase-map reconstruction workflow
└── src/
    ├── calibration.py                # Calibration helpers
    ├── cylindrical_analysis.py       # Cylindrical Abel-inversion and density analysis
    ├── data_analysis.py              # HDF5 file discovery and access facade
    ├── phase_extraction.py            # Fourier-based phase extraction functions
    ├── reading_hdf5.py               # HDF5 reader and camera-image decoding
    └── slit_analysis.py               # Phase-map cropping, depth, and density analysis
```

## Processing workflow

The current workflow is notebook-driven:

1. Place interferometry HDF5 files in a data directory.
2. Read image data and acquisition metadata with `reading_hdf5.py` and `data_analysis.py`.
3. Select reference and experiment images and match them according to the acquisition metadata.
4. Detect the nozzle edge and nozzle x-range with `calibration.py`.
5. Fourier-filter the interferograms and extract a wrapped phase difference with `phase_extraction.py`.
6. Use `slit_analysis.py` for slit/nozzle depth and density analysis, or `cylindrical_analysis.py` for cylindrical inversion and density analysis.
7. Save phase maps or derived profiles as NumPy arrays and plots from the notebook workflow.

The lower-level functions in `phase_extraction.py` provide the Fourier-processing workflow for selecting ROIs, finding the dominant frequency, demodulating the images, and extracting a wrapped phase difference.

## Requirements

The code is Python-based and uses scientific-computing, image-processing, and notebook packages, including:

- Python 3.10 or newer recommended
- NumPy
- SciPy
- Matplotlib
- scikit-image
- h5py
- OpenCV (`opencv-python`)
- Jupyter Notebook or JupyterLab

Create an environment and install the dependencies, for example:

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install numpy scipy matplotlib scikit-image h5py opencv-python jupyter
```

## Configure data directories

`config.py` defines the locations used for raw files and generated results. By default, it points to a Windows-specific local path. Override that path with the `NOZZLE_DATA_DIR` environment variable before importing the project:

```bash
# macOS/Linux
export NOZZLE_DATA_DIR=/path/to/nozzle-data

# Windows PowerShell
$env:NOZZLE_DATA_DIR = "D:\\path\\to\\nozzle-data"
```

The following subdirectories are created automatically beneath the configured data directory:

- `files/` — raw HDF5 files
- `phase_maps/` — generated phase maps
- `density_measurements/` — density-profile results
- `density_maps/` — generated density maps

## Running the notebooks

Launch Jupyter from the repository root so that imports such as `from src...` resolve correctly:

```bash
jupyter lab
# or
jupyter notebook
```

Open one of the notebooks in `notebooks/` and update its input paths and calibration values for the dataset being processed. The notebooks contain the exploratory, dataset-specific workflow and visual checks.

## Example: extract a wrapped phase map

The HDF5 folder must contain a matched reference and experiment scan. The helper below uses the default ROI unless one is supplied:

```python
from src import phase_extraction as pe

folder = r"/path/to/interferometry_scan"
roi = [1000, 2200, 700, 4000]

_, _, ref_roi, exp_roi = pe.get_interferometry_images(folder, roi=roi)
ref_fourier = pe.get_fourier(ref_roi)
exp_fourier = pe.get_fourier(exp_roi)
frequency = pe.get_dominant_frequency(ref_fourier)
phase = pe.get_delta_phase_wrapped(
    ref_fourier,
    exp_fourier,
    frequency,
)
```

## Example: estimate depth and density

```python
import numpy as np
from src.slit_analysis import (
    crop_and_format_phase_map,
    estimate_depth_profile,
    phase_to_density,
)

phase = np.load("/path/to/phase_map.npy")
px_to_mm = 1.0 / 100.0  # replace with the dataset calibration

cropped = crop_and_format_phase_map(
    phase,
    nozzle_edge_y=phase.shape[0],
    px_to_mm=px_to_mm,
    max_height_mm=6.0,
)

y_mm, depth_mm, _ = estimate_depth_profile(
    cropped,
    px_to_mm=px_to_mm,
    nozzle_opening=6.0,  # replace with the physical nozzle opening
)

density, x_mm, y_density_mm = phase_to_density(
    cropped,
    px_to_mm=px_to_mm,
    depth_y_mm=y_mm,
    depth_profile_mm=depth_mm,
    gas="argon",
)
```

The density conversion currently supports `argon` and `helium`. Verify the wavelength, gas constants, nozzle dimensions, and calibration values before using results for quantitative analysis.

## Data format

Input scans are expected to be HDF5 files containing:

- camera data under the `cameras` group;
- experiment trigger metadata under `pulse_generators/qc_a/pulse_generator_channels/experiment_image_trigger`;
- Parker-valve state under `pulse_generators/qc_a/pulse_generator_channels/parker_valve_trigger`;
- acquisition time data under `main/time`.

`reading_hdf5.py` decodes the camera payload into NumPy arrays and validates the expected image format.

## Notes and limitations

- This repository does not currently provide a packaged command-line interface or an automated test suite.
- Several workflows use interactive Matplotlib plots, so a graphical session may be required.
- The default paths and some notebook parameters are machine- and dataset-specific; update them before running the analysis.
- Large HDF5 files and generated NumPy phase maps are data artifacts and should generally remain outside version control.
