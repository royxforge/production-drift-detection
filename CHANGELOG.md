# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **Lint step was failing on every run**: CI runs `black --check`, `isort --check-only` and `flake8` over `src tests`, but the tree was not formatted (28 files) and flake8 had no configuration, so it enforced its 79-character default against 100-character code. A `.flake8` (100 characters, `E203`/`W503` ignored for black compatibility) now exists, the tree is formatted, and unused imports/variables flagged by pyflakes were removed (`server.py` also dropped a `global` declaration that only mutated a list in place).
- **README benchmark headline contradicted its own table**: the summary line claimed ADWIN ran at a 0.80 false-positive rate on a 10-batch run, while the 20-seed table below it (backed by `benchmark_results_rigorous.txt`) reports 46.5% ± 6.2%. The headline now cites the committed numbers: MMD and KL at 0.0% FPR, PSI and ADWIN at 39.9% and 46.5% FPR for 100% and 97.7% detection.

- Probability validation and KL/PSI calculations now handle one-dimensional inputs, clipping, empty/degenerate bins, and finite-value boundaries consistently; monitor histories and correlation inputs enforce bounded, aligned windows.
- Benchmark trials use deterministic seeds and average repeated runs. Detection latency, early-warning indices, sensitivity slopes, and threshold rules now use consistent definitions, including ADWIN absolute change points and MMD singleton denominators.
## [0.5.0] - 2026-10-13

### Added

- **`driftdetect` command-line interface**: the detectors were only reachable from Python, so wiring a drift check into cron, CI, or an orchestrator meant writing a script first. The package now ships a `driftdetect` console script (equivalently `python -m production_drift_detection.cli`) with two subcommands:

  ```bash
  # Fit on the leading half of a column, test drift on the rest
  driftdetect detect --input scores.csv --column score --detector psi --threshold 0.1
  driftdetect detect --input scores.csv --column score --fail-on-drift --output report.json
  driftdetect generate-sample --output sample.csv --rows 1000 --shift 2.0
  ```

  `detect` fits the chosen detector (`psi`, `kl`, `mmd`, or `adwin`) on the leading `--reference-fraction` of the column (default 0.5) and evaluates the trailing window, printing the verdict, score, threshold, and severity. `--output` writes the same report as JSON for dashboards, and `--fail-on-drift` exits `1` when drift is flagged so a scheduled job fails instead of only logging. Exit codes: `0` clean, `1` drift with `--fail-on-drift`, `2` invalid usage or unreadable input (missing file, absent column, an unknown detector name, or a `--reference-fraction` outside `(0, 1)`).

### Fixed

- **Packaging metadata**: `pyproject.toml` had a malformed `version = "0.4.0""` line (stray quote) and `[tool.mypy] python_version` had been overwritten with the package version; both are corrected so the file parses (previously `pip`/`pytest` could not read the project config).
- **Python 3.9-3.11 compatibility**: `benchmark_rigorous.py` built an f-string containing a backslash escape (`\'`) inside the expression, which is a syntax error before Python 3.12; the header labels are hoisted into local variables.
- **Corrupted case-study notebook**: `notebooks/production_drift_detection_case_study.ipynb` stored raw newlines inside a JSON string, so the file was not valid JSON and could not be opened; the escapes are repaired.
- **Version consistency**: `production_drift_detection.__version__` and the dashboard `FastAPI(version=...)` reported `0.1.0` instead of the released `0.4.0`; both now derive from the single package version.

## [0.4.0] - 2026-09-26

### Fixed

- **Packaging (critical)**: `packages.find include` corrected to `production_drift_detection*` (was `production-drift-detection*`); the wheel previously contained no package and `import production_drift_detection` failed after `pip install`.
- **MMD detector**: kernel bandwidth is resolved once at `fit` time from the reference sample and reused by every `score` call (previously re-estimated from each batch, mixing incompatible kernels); batch subsampling is seeded via the new `seed` parameter.
- **PSI detector**: `bin_strategy` is honored -- `"uniform"` now produces `linspace` edges instead of silently using quantiles for both strategies.
- **ADWIN detector**: change-detection threshold corrected to the paper's Hoeffding bound `sqrt((1/(2m))·ln(4n/δ))` (the old formula shrank with window size and missed detections); split search uses prefix sums over dyadic candidates (O(W)/update instead of O(W²) mean recomputation).
- **DataFrame inputs**: `validate_array` accepts `pd.DataFrame` (previously `StreamMonitor.process_batch` typed `ndarray | DataFrame` but rejected DataFrames).

### Changed (breaking)

- **`StreamMonitor.process_batch` no longer auto-fits on the first batch**: callers must call `fit()` explicitly; silently fitting on the first batch scored the reference against itself.
- **Dashboard CORS**: default origin list is now `http://localhost:8501` (override with `DRIFT_DASHBOARD_CORS_ORIGINS`), restricted to `GET`; `/api/confidence` histories are capped at 500 points via new bounded getters.

---

## [0.3.0] - 2026-07-20

### Changed

- **Git remote URL**: Updated from `royxlead/production-drift-detection.git` to `royxforge/production-drift-detection.git` to reflect the permanent repository home under the royxforge GitHub organization.

---

## [0.2.0] - 2026-07-20

### Added

- **Community health files**: Added `CODE_OF_CONDUCT.md` (Contributor Covenant v2.1), `CONTRIBUTING.md` (contribution guidelines), `SECURITY.md` (vulnerability reporting policy), and `CITATION.cff` (citation metadata). These files establish project governance, community participation guidelines, and academic attribution framework.

---

## [0.1.0] - 2026-07-14

### Added

- **Model Integration Adapters:**
  - `SklearnAdapter` for Scikit-learn model wrappers enabling unified predict interfaces with integrated drift and confidence monitoring.
  - `PyTorchAdapter` for PyTorch model wrappers with GPU support, softmax probability extraction, and confidence scoring.
  - `HFAdapter` for HuggingFace Transformers integration with text classification pipelines, initially defaulting to DistilBERT SST-2, with configurable model selection and device placement.

- **Confidence Monitoring System:**
  - `ConfidenceMonitor` class tracking mean confidence, predictive entropy, classification margin (top-2 gap), trend direction, expected calibration error approximation, and overconfidence or underconfidence ratios across prediction batches.

- **Stream Monitoring Infrastructure:**
  - `StreamMonitor` for batch ingestion workflows with rolling statistics, automatic detector coordination, and multi-detector fusion for status reporting.

- **Empirical Validation Framework:**
  - `empirical_validation.py` with a 30-trial experimental protocol across 3 experiment types and 10 random seeds, testing the hypothesis that confidence degradation precedes drift detection under gradual covariate shift.
  - `empirical_validation_results.txt` documenting the findings across LogisticRegression and PyTorch NN model classes, two drift types (covariate shift and perturbation), and three detectors (KL, PSI, MMD).

- **Rigorous Benchmark Suite:**
  - `run_benchmark.py` and `benchmark_rigorous.py` implementing a 20-seed, 5-feature, 2000-sample reference evaluation with drift magnitude 2.0 across 10-batch ramp and 40-batch full-strength duration.
  - Metrics reporting with mean plus or minus 2x standard error of the mean for approximate 95% confidence intervals, including false positive rate, detection rate, ROC AUC, Cohen's d, composite rank, and detection latency.

- **Documentation Consolidation:**
  - Production usage guide and comprehensive project Q&A added to project documentation.
  - All separate research notes merged into the primary README.md. The separate `docs/` directory was removed.

### Changed

- **Package Rename:** The package was renamed from `DriftWatch` (v0.1.0 initial release) to `production-drift-detection` to better reflect the production monitoring scope and to align with the new namespace structure under `src/production_drift_detection/`.
- **README.md Updates:** Multiple revisions improving documentation clarity, updating benchmark result tables, fixing formatting, and advancing the software year to 2026.
- **Threshold Calibration Guidance:** Documentation now recommends MMD as the primary detector (zero false positive rate, perfect AUC, immediate detection) with KL Divergence as a secondary signal, and advises recalibration of PSI and ADWIN thresholds before production deployment based on empirical benchmark results.

### Research Findings

- An empirical study across 30 trials found that the confidence-drift lead-lag relationship is detector-dependent and non-deterministic under gradual covariate shift. Confidence precedes drift in 20 to 40 percent of trials depending on the detector and model class combination. The hypothesis that confidence reliably precedes drift (H1) was not supported.
- Cross-correlation analysis confirmed meaningful co-movement between confidence and drift signals, with maximum correlations ranging from 0.38 to 0.77 across detectors, indicating that confidence tracks drift even when it does not reliably precede it.

## [0.1.0-alpha] - 2026-06-06

### Added

- **Core Drift Detection Library:**
  - Four drift detectors with a unified `fit`, `score`, `detect`, and `summary` API:
    - `KLDivergenceDetector`: Kullback-Leibler divergence with Laplace smoothing for numerical stability. Achieves zero false positive rate and ROC AUC of 0.9995 under benchmark conditions.
    - `PSIDetector`: Population Stability Index using binned proportion comparisons. Standard convention thresholds (stable below 0.1, moderate shift 0.1 to 0.25, significant shift above 0.25).
    - `MMDDetector`: Maximum Mean Discrepancy with RBF kernel and median heuristic for automatic bandwidth selection. Top-ranked detector with zero false positive rate and perfect ROC AUC of 1.0.
    - `ADWINDetector`: Adaptive Windowing for online drift detection using Hoeffding-bound change detection without requiring full historical data storage.

- **Alerting System:**
  - Four-tier alert severity levels: Healthy, Watch, Warning, Critical.
  - `AlertRule` schema and `AlertEngine` for threshold-based and rolling-window rule evaluation.
  - Configurable rule definitions and structured alert output with timestamps.

- **Synthetic Drift Generator:**
  - `DriftGenerator` class supporting 8 drift types: covariate shift, prior shift, gradual drift, sudden drift, missingness drift, feature perturbation, Gaussian noise, and feature corruption.
  - Reproducible random state control and configurable number of features.

- **Interactive Dashboard:**
  - FastAPI backend with 6-page Chart.js frontend: Overview, Drift Monitoring, Feature Analysis, Confidence Monitoring, Confidence-Drift Correlation, and Alerts.
  - Real-time score trending, per-feature drift heatmaps, and filterable alert log with severity indicators.

- **Evaluation and Benchmarking:**
  - `BenchmarkFramework` class with standardized benchmark runner, sensitivity analysis across drift magnitudes, and comprehensive metric reporting.
  - Standard benchmark runner in `benchmarks.py` with results output to `benchmark_results.txt`.

- **Utility Modules:**
  - Statistical functions for distribution comparison and confidence intervals.
  - Input validation decorators for detector parameters and data shapes.
  - Structured logging with configurable verbosity levels.

- **Test Suite:**
  - Unit tests covering all detectors, monitors, alerts, correlation analysis, dashboard components, and drift generation.
  - Integration tests for cross-module workflows.

### Changed

- Repository restructured from flat layout to organized module hierarchy under `src/production_drift_detection/` with subpackages for detectors, monitors, alerts, correlation, data, integrations, evaluation, dashboard, and utilities.

### Notes

- This project was originally released under the name DriftWatch before being renamed to production-drift-detection in a subsequent revision.
- This alpha release establishes the core library architecture and API contracts. Threshold calibration for PSI and ADWIN detectors was identified as a necessary step before production deployment, with optimal thresholds of 0.1898 and 0.3778 respectively (versus default 0.1).
- The MMD detector demonstrated optimal calibration at threshold 0.0108 versus the default 0.05, though the performance gain from recalibration was marginal (F1 improvement of 0.0006).
