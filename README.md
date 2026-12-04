# MediCrosstalk

An explainable multi-organ disease-classification research prototype. Compare isolated Random Forest predictions with cross-organ neural models, inspect directed organ-input combinations, and explore saved model explanations through a local medical-style interface.

![MediCrosstalk research interface](docs/interface-preview.jpg)

## Features

- Five endpoint models: hypertension, albuminuria, steatosis, the supplied adenocarcinoma label, and obesity.
- Patient inputs with validation, sample-profile reset, and explicit stale-result indicators.
- Isolated and cross-organ prediction comparisons.
- Twenty directed pairwise input-ablation comparisons.
- Saved SHAP, gradient-attribution, organ-contribution, and performance figures.
- JSON export of patient inputs and predictions.
- Local inference using the included trained models; no retraining is required for the demo.

## Run the interface

Use the existing project environment if available:

```bash
bash run_ui.sh
```

Open **http://127.0.0.1:8000**. Keep the terminal running; press **Ctrl+C** to stop.

For a fresh checkout, prepare an environment matching the working Python 3.14 setup:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash run_ui.sh
```

The dependency versions record the environment used for the verified presentation demo. Installation on other operating systems or Python versions has not been verified. Saved pickle models are version-sensitive; use trusted project model files only.

If port 8000 is occupied:

```bash
bash run_ui.sh --port 8001
```

Open http://127.0.0.1:8001 instead. Set `PROJECT_PYTHON` to use another prepared Python environment.

## Terminal demo

```bash
bash run_demo.sh
bash run_demo.sh --demo --organ H --show-pairwise
bash run_demo.sh --demo
```

The last command opens the organ-selection menu. Codes: H, K, L, P, A, ALL; Q exits.

## Project structure

```text
app.py                   Local HTTP interface and request validation
web/                     HTML, CSS, JavaScript, and favicon
run_ui.sh                Interface launcher
run_demo.sh              Terminal prediction launcher
pipeline/                Organ pipelines, prediction, XAI, and plotting
pipeline/outputs/        Saved models, predictions, metrics, and figures
dataset/                 NHANES source files, merge scripts, and merged data
docs/interface-preview.jpg
requirements.txt         Versions from the working environment
UI_GUIDE.txt             Presentation flow and detailed functionality notes
```

## How prediction works

1. Validate the entered patient measurements.
2. Prepare derived features and apply saved imputers/scalers.
3. Evaluate the target-organ Random Forest baseline.
4. Evaluate the target-specific cross-organ neural model.
5. For each external organ, retain that organ's inputs while setting the other external inputs to zero in standardized space.
6. Display probabilities and differences in percentage points.

Layer 2 consumes biomarker groups directly. It does not average Layer 1 organ probabilities. A pairwise score is an input-ablation result from the existing Layer 2 model, not a separately trained two-organ model.

## Saved evaluation results

| Endpoint | Layer 1 AUROC | Layer 2 AUROC | Selected Layer 2 model |
| --- | ---: | ---: | --- |
| Hypertension | 0.7839 | 0.8163 | Gated bilinear fusion |
| Albuminuria | 0.8185 | 0.8142 | Target-centric cross-attention |
| Steatosis | 0.7980 | 0.8779 | Target-centric cross-attention |
| Adenocarcinoma label | 0.7807 | 0.7873 | Gated bilinear fusion |
| Obesity | 0.8130 | 0.8852 | Directed Bio-GNN |

Values are taken from the saved `metrics_summary.csv` files. These are exploratory results: the current Layer 2 selection uses test AUROC, and some preprocessing statistics are computed before splitting. They are not an independently validated clinical benchmark.

## Data and interpretation

The merged CSV contains 15,560 participant rows, including 9,693 adults. Source measurement files are from NHANES, which combines interviews, examinations, and laboratory measurements: [CDC NHANES](https://www.cdc.gov/nchs/nhanes/about/index.html).

The supplied disease-label columns require documented provenance, particularly `Adenocarcinoma`; the available merging scripts do not reproduce their creation. Do not interpret the column name as evidence of confirmed cancer diagnoses.

- Scores describe model class probabilities, not validated future disease risk.
- Differences between models are not measured prediction error or causal disease effects.
- Layer 1 versus Layer 2 changes both the input set and model architecture.
- XAI figures are saved study-level explanations, not current-patient explanations.
- Correlations and odds ratios describe associations, not progression over time.
- Pancreas recall and F1 are zero at the saved classification threshold.
- Kidney AUROC is slightly lower with the selected cross-organ model.
- Clinical calibration, external validation, and survey-design-aware population inference have not been established.
- Platelet count and serum albumin are collected by the UI but are not used by the active prediction feature sets.

This is an academic research prototype, not a diagnostic device.

## Verification

The saved-model demo and browser interface were checked on the original Mac environment. Five organ predictions matched the terminal output; all twenty directed pairwise scores were finite. Three different sample profiles produced different Layer 2 scores for every organ, and repeated identical inputs reproduced the same scores. Input validation, XAI figure loading, organ selection, JSON export, and the narrow-screen layout were checked. No models were retrained during interface development or packaging.

The local `.venv`, Python caches, credentials, and temporary spreadsheet files are excluded from Git.
