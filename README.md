# Blue Crab Stress Analysis

An end-of-year academic project exploring blue crab stress through biomarker data, machine learning, and experimental image analysis. A Flask dashboard brings together dataset upload, statistical exploration, classification, and visual question answering.

## Features

- Upload CSV or Excel datasets and inspect biomarker statistics.
- Explore distributions, density curves, and biomarker differences across stress classes.
- Train a Random Forest classifier and inspect its confusion matrix and feature importance.
- Compare biomarker groups with one-way ANOVA.
- Explore crab images with a local LLaVA 1.5 7B model and a YOLO-based image validation step.
- Use a French-language dashboard with background processing and model-status endpoints.

## Technology

Python, Flask, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, PyTorch, Transformers, and Ultralytics.

## Run locally

From the project directory, create a Python environment and install the application dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
python app.py
```

Open `http://localhost:5000` in your browser. The application starts loading the vision model in a background thread. Its first run requires internet access to download model files; allow substantial disk space and memory. A compatible GPU can accelerate inference. Optional 4-bit quantization requires a compatible CUDA setup and `bitsandbytes`; without it, the code attempts a higher-memory fallback.

The dependency list combines the original tabular requirements with the packages imported by the application. A fresh installation and full application run have not yet been verified for this portfolio copy.

## Dataset

The original dataset is excluded while its source and redistribution permission are being confirmed. To use the dashboard, upload your own compatible CSV or Excel file. For the original command-line workflow, place the dataset at `Data/Anxiety BC Dataset.xlsx` and run `python main.py`.

The target column is `Stress_Class`, containing `Low_Stress`, `Moderate_Stress`, or `High_Stress`. The preprocessing code removes `Crab_ID` from model features when present. Other feature columns must be numeric and match the biomarkers expected by the dashboard; see `BIOMARKERS_INFO` in `src/descriptive_analysis.py`.

## Project structure

```text
app.py                         Flask dashboard and API routes
main.py                        Original tabular analysis workflow
src/preprocessing.py           Dataset loading, cleaning, and target encoding
src/modeling.py                Model comparison, training, and evaluation
src/descriptive_analysis.py    Dashboard statistics and plotting
code/vlm_blue_crab_llava.py     LLaVA image analysis and YOLO validation
code/descriptive_analysis.py   Additional exploratory analysis
templates/                     Dashboard HTML templates
static/style.css               Dashboard styling
requirements.txt               Original tabular dependencies
requirements-app.txt           Application installation entry point
```

The existing `test_*.py` files are manual diagnostics and integration scripts. Several require a running local server, sample images, or downloaded models; they are not an isolated automated test suite. The additional exploratory analysis script requires `shap`, listed in `code/requirements.txt`.

## Scope and limitations

This is an academic prototype. Image-based stress descriptions are exploratory and have not been established as a validated measure of an animal's physiological or psychological state. No reproducible accuracy benchmark is claimed in this README.

The app uses process-wide state, writes plots to shared filenames, and starts Flask in debug mode on all network interfaces. Run it in a trusted local environment; deployment requires further work on upload handling, state isolation, and server configuration. Model and dependency licenses apply separately.

Installed environments, temporary uploads, logs, generated plots, and model weights are excluded from this source copy. The original project archive is preserved separately.
