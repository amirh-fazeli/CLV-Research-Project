# Evaluating the Transferability of a Hybrid Stacking Ensemble for Customer Lifetime Value Prediction in Grocery Retail

**Authors:** Amirhossein Fazeli, Shraddha Gharwade and Tanya Sharma  
**Affiliation:** Jean Monnet University, Faculty of Science and Technology, Saint-Étienne, France

This research adapts the hybrid stacking framework of [Haddadi & Hamidi (2025)](https://doi.org/10.1016/j.chbr.2025.100616) to dunnhumby’s The Complete Journey grocery dataset. The prediction target is observed household revenue over the next 12 recorded weeks, used as a fixed-horizon proxy for customer lifetime value (CLV), not lifetime profit.

The eleven-notebook workflow compares Restricted and Full feature sets, with and without PCA, using linear stacking and a standalone deep neural network (DNN). The Full feature set adds BG-NBD, Gamma-Gamma, K-means and Markov-chain indicators. A neural meta-learner is outside the scope of the final workflow. See [METHODOLOGY.md](METHODOLOGY.md) for methodological choices and differences from the reference paper.

## Project structure

```text
.
├── data/
│   ├── raw/                     # Original dataset CSVs (local)
│   ├── intermediate/            # Generated joblib checkpoints (local)
│   └── processed/               # Generated feature and model-ready CSVs
├── notebooks/                   # 01–11, in execution order
├── paper/
│   ├── CLV_Research_Paper.pdf
│   ├── CLV_Research_Paper_LaTeX.zip
│   └── CLV_Supplementary_Metrics.pdf
│   ├── Reference_Paper.pdf
├── presentation/
│   └── CLV_Presentation.pptx
├── results/                     # Numbered experiment output directories
├── utils/
│   ├── config.py
│   ├── metrics.py
│   ├── modeling.py
│   └── __init__.py
├── .gitignore
├── export_reproducibility.py
├── METHODOLOGY.md
├── README.md
├── requirements.txt
└── venue.txt
```

This tree summarizes the submission files and computational folders; generated files are not individually listed. `project_tree.txt` is a temporary directory listing used for review and is not required for execution or submission.

## Setup (Windows)

Download [The Complete Journey dataset](https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey) and place the following three original files in `data/raw/`:

- `transaction_data.csv`
- `hh_demographic.csv`
- `product.csv`

Reuse the same working virtual environment if available. For a fresh environment, run the following commands from the repository root:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --user --name clv_research --display-name "Python (CLV Research)"
.venv\Scripts\python.exe -m jupyterlab
```

Launch Jupyter from the project root, open the notebooks in `notebooks/`, select the same CLV Research kernel in every notebook, and execute 01–11 in order. Keep the updated path-aware configuration and all four utility files in `utils/`. Notebook 11 uses scikit-learn MLPRegressor; TensorFlow is not required. Prefer a fresh project directory or back up old intermediate/results folders to avoid mixing outputs. The notebooks regenerate the intermediate checkpoints from the raw CSVs. Do not mix checkpoints from different runs or earlier notebook versions.

## Notebook order and dependencies

| Notebook | Reads checkpoint(s) | Writes checkpoint |
|---|---|---|
| 01 Data cleaning | Raw CSVs | 01 |
| 02 Feature engineering | 01 | 02 |
| 03 EDA | 01, 02 | None (diagnostic) |
| 04 Probabilistic models | 02 | 04 |
| 05 Customer segmentation | 04 | 05 |
| 06 Markov Chain | 05 | 06 |
| 07 ML preprocessing | 06 | 07 |
| 08 Model training | 07 | 08 |
| 09 Model evaluation | 08 | 09 |
| 10 Feature ablation | 07, 08, 09 | None (reports) |
| 11 Deep learning comparison | 07 checkpoint; validation predictions from 08 and test predictions from 09 | None (reports) |

Each notebook writes any reports to its own numbered results directory. Checkpoints live in data/intermediate and are trusted-local-only, version-sensitive joblib files. Notebook 10's final cell exports CSV datasets and environment versions; it may also be run separately with `python export_reproducibility.py` using the active project environment. Outputs: data/processed/ and results/10_feature_ablation/reproducibility/.

Notebook 11 (`11_deep_learning_comparison.ipynb`) reuses the existing preprocessed matrices and benchmark predictions. If notebooks 07–09 have already run successfully with current inputs, it can be executed independently without retraining the stacking models. It trains 20 standalone networks (four configurations × five seeds), selects the configuration by mean validation MAE, and saves evaluation summaries, seed-level metrics, predictions, settings, plots and paired bootstrap comparisons to `results/11_deep_learning_comparison/`.

## Main outputs

| Location | Content |
|---|---|
| `results/01_data_cleaning/` | Transaction anomaly diagnostics |
| `results/03_exploratory_data_analysis/eda/` | Descriptive statistics, correlation and activity figures |
| `results/05_customer_segmentation/kmeans_drift/` | Cluster stability, switching and segmentation profiles |
| `results/06_markov_chain/markov_thresholds/` | State threshold diagnostics and transition matrices |
| `results/07_ml_preprocessing/pca_dimension_comparison.csv` | Encoded and retained feature dimensions |
| `results/08_model_training/` | Validation predictions and scores |
| `results/09_model_evaluation/` | Main stacking, PCA and baseline comparisons, test predictions |
| `results/10_feature_ablation/ablation/` | Ablation predictions, validation/test scores and paired bootstrap results |
| `results/10_feature_ablation/reproducibility/` | Dataset manifest, environment and locked requirements |
| `results/11_deep_learning_comparison/` | DNN scores, comparisons, training curves and experiment settings |

## Key findings

Stacking improves MAE relative to individual learners and the standalone DNN. PCA improves both architectures. Statistical enrichment benefits mean DNN performance but provides no consistent advantage for PCA stacking. Normalized K-means reduces cluster drift, and the adapted Markov states distinguish purchasing behavior. The historical spending-rate baseline achieves the lowest test MAE (186.14 USD), compared with Restricted PCA stacking (189.87) and Full PCA DNN (233.61, five-seed mean). See [METHODOLOGY.md](METHODOLOGY.md) for qualifications. In particular, the DNN enrichment comparison is descriptive and concerns all four features jointly; no dedicated Full–Restricted DNN uncertainty interval was computed.

## Reproducibility

Shared helpers in `utils/` contain paths, metric calculations and base learner definitions. Statistical calculations and modeling loops remain visible in notebooks. The reorganized workflow was executed locally; comparison of the 17 matching ablation CSVs from before and after the reorganization found numerical agreement within floating-point tolerance. Notebook 11 was also executed locally.

The recorded environment includes Python 3.11.0, NumPy 1.26.4, pandas 2.3.3, scikit-learn 1.6.1 and joblib 1.6.0; notebook 10 also records SciPy 1.15.3, XGBoost 3.2.0 and Lifetimes 0.11.3. Refer to the exported `requirements-lock.txt`, `environment.json` and `dnn_experiment_settings.json` rather than inferring historical package versions. The test period was previously inspected, so comparisons are exploratory. The target is fixed-horizon revenue, not lifetime profit; the final test target contains 83 recorded days.

## Research deliverables

| File | Description |
|---|---|
| [Research paper](paper/CLV_Research_Paper.pdf) | Final manuscript; intended submission version is 15 pages |
| [LaTeX source](paper/CLV_Research_Paper_LaTeX.zip) | Editable manuscript source, figures and supplementary source for Overleaf |
| [Supplementary metrics](paper/CLV_Supplementary_Metrics.pdf) | Expanded supplement (intended seven-page version), additional diagnostics and detailed evaluation results |
| [Presentation](presentation/CLV_Presentation.pptx) | Ten-minute scientific talk with speaker notes and Q&A backup slides |
| [Methodology](METHODOLOGY.md) | Detailed implementation choices and limitations |
| [Publication venue](venue.txt) | Proposed Journal of Marketing Analytics and selection rationale |

## Repository and data handling

Keep raw datasets and generated joblib checkpoints locally. The repository includes a `.gitignore`; verify its rules and Git tracking status before publishing. The raw CSVs can be obtained from the cited dataset source, and the checkpoints can be regenerated by executing notebooks 01–11. Only load trusted local joblib files, because serialized objects can execute code when loaded and depend on library versions.

Before sharing household-level processed data or prediction exports publicly, check dataset redistribution terms. Keep the permitted result files and reproducibility records available to the evaluator. `project_tree.txt` is not a research deliverable.

## Reference

Haddadi, A. M., & Hamidi, H. (2025). A hybrid model for improving customer lifetime value prediction using stacking ensemble learning algorithm. *Computers in Human Behavior Reports, 18*, 100616. https://doi.org/10.1016/j.chbr.2025.100616
