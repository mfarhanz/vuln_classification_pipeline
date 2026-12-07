<a id="readme-top"></a>

# 2026 CVE Severity Prediction & Triage Pipeline (`vuln_classification_pipeline`)

This repository contains the reference implementation and experimental pipeline for our paper, *"A Feature Driven Data Mining Framework for Software Vulnerability Severity Classification"*. It provides an end-to-end machine learning pipeline for predicting Common Vulnerabilities and Exposures (CVE) severity classes (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) from vulnerability descriptions, Common Weakness Enumeration (CWE) identifiers, Common Platform Enumeration (CPE) / affected product counts, reference metadata, and CNA source features—paired with confidence-based triage routing (`AUTO`, `REVIEW: low confidence`, `REVIEW: possible LOW`).

> **Note on Script Naming:** In the current workspace/repository, the initial ingestion and EDA scripts are named `data_ingest.py` (**Stage 1: Data Ingestion & Hygiene**) and `eda_analysis.py` (**Stage 2: Exploratory Data Analysis**). `build_quarantine_features.py` is a companion utility script that extracts all 30 feature-store fields for quarantined CVE records.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Requirements](#2-requirements)
3. [Procedure & Execution Steps](#3-procedure--execution-steps)
4. [Repository Structure](#4-repository-structure)
5. [File Definitions](#5-file-definitions)
6. [Domain & Data Findings](#6-domain--data-findings)
7. [Pipeline Architecture & Mathematical Formulation](#7-pipeline-architecture--mathematical-formulation)
8. [Experiments & Evaluation Results](#8-experiments--evaluation-results)
9. [Design Trade-Offs, Limitations & Future Directions](#9-design-trade-offs-limitations--future-directions)
10. [References](#references)
11. [Contributors](#contributors)
12. [License](#license)
---

## 1. Project Overview

### 1.1 Problem Statement

Security triage teams receive thousands of CVE disclosures across heterogeneous Common Numbering Authorities (CNAs) and vulnerability databases. While official CVSS v3.1 base scores and severity bands map deterministically from eight base metrics once assigned, early or incoming records—or quarantined/unvetted records—benefit from automated severity estimation and calibrated human-in-the-loop review routing.

Supporting *"A Feature Driven Data Mining Framework for Software Vulnerability Severity Classification"*, this project implements a **three-stage ensemble and triage workflow** trained on 2026 NVD records (`2026-01-01` to `2026-10-08`):

1. **Stage 0 (Base Models):**
* **Model A (Text Logistic Regression):** Direct 4-class classification over word (1–2) and character (3–5) TF-IDF features.
* **Model B (CVSS-Metric Route):** Eight metric-specific classifiers predicting the eight CVSS v3.1 base metrics, composed across all $2,592$ valid metric combinations via the exact CVSS v3.1 base score formula and summed into severity band probabilities.
* **Model C (Attribute Stack):** Gradient-boosted trees combining Stage 0 probabilities, log-scaled structural/reference/CPE counts, domain text-cue indicators, out-of-fold target profiles (`cwe_primary`, `source_identifier`), and nearest-neighbor features.


2. **Stage 1 (Three-Class Blend):** A log-loss-optimized, shrinkage-regularized weighted blend of Models A, B, and C predicting `MEDIUM-or-below` (merging `LOW` and `MEDIUM`), `HIGH`, and `CRITICAL`.
3. **Stage 2 (Global `LOW` Screen & Triage Routing):** A dedicated `LOW`-probability check (`p_low_check` from the metric route) against a calibrated threshold (`low_threshold`), producing final predictions and operational actions (`AUTO`, `REVIEW: low confidence`, `REVIEW: possible LOW`).

### 1.2 How `nvdcve_2026.jsonl` Was Derived

`data/nvdcve_2026.jsonl` is **not** generated from the local Git mirror (`feeds/`); it is created beforehand in a separate preprocessing script outside this repository by flattening deeply nested JSON records obtained from the **NVD CVE website/API** into JSON Lines (one JSON object per line, retaining most—though not all—raw fields such as `id`, `sourceIdentifier`, `published`, `lastModified`, `vulnStatus`, `descriptions`, `affected`, `metrics`, `weaknesses`, `configurations`, and `references`).

By contrast, the local `feeds/` directory is a sparse clone of the public NVD JSON mirror (`[https://github.com/fkie-cad/nvd-json-data-feeds](https://github.com/fkie-cad/nvd-json-data-feeds)`), used by `extract_vectors.py` (and indirectly verified in `nvd_pipeline.py` and `nvd_deploy.py`) to extract primary CVSS v3.1 vector strings and base scores strictly as **training targets and formula-verification ground truth**, never as inference-time features.

---

## 2. Requirements

* **Python:** Python 3.x with a virtual environment (`venv`).
* **Git:** Required for the sparse shallow clone of the NVD JSON mirror (`fkie-cad/nvd-json-data-feeds`); by default this is supplied with the current repository, so this git step can be skipped.
* **Python Packages:**
```bash
pip install pandas numpy scipy scikit-learn joblib
```

### Prerequisites
* **Existing Input Dataset:** `data/nvdcve_2026.jsonl` (flattened NVD CVE JSONL derived from NVD CVE site data).

---

## 3. Procedure & Execution Steps

### 3.1 End-to-End Procedure

1. **Ingest & Clean:** Filter `data/nvdcve_2026.jsonl` to produce `data/nvd_clean_feature_store.jsonl` (`11,690` clean rows) and `data/nvd_quarantine_log.jsonl` (`59,574` quarantined rows).
2. **Build Quarantine Features (Optional / Batch Scoring Prep):** Extract the 30-column feature store schema for quarantined CVEs into `data/nvd_quarantined_features.jsonl`.
3. **Run EDA:** Audit class counts, anomalies, robust spread metrics, correlations, and duplicate descriptions into `data/nvd_eda_report.json`.
4. **Extract CVSS v3.1 Vectors:** Sparse-checkout `CVE-2026` from the NVD JSON mirror into `feeds/` (already done for this repository) and extract primary v3.1 vectors and scores into `data/vectors.csv`.
5. **Evaluate Ensemble Pipeline:** Run `nvd_pipeline.py` to verify the CVSS v3.1 formula, run time-ordered OOF/blend/LOW-check evaluation, and write `results/report.json` and `results/test_predictions.csv`.
6. **Validate Deployment on Holdout:** Train `model.joblib` with `--holdout` to save `holdout_test.jsonl`, then score `holdout_test.jsonl` to verify holdout accuracy, `AUTO` precision, and `LOW` review behavior.
7. **Train Final Model & Score Target Batch:** Train `model.joblib` on all labeled records (without `--holdout`) and run `nvd_deploy.py score` on the target JSONL file (such as `data/nvd_quarantined_features.jsonl`), producing the scored CSV and `<out_stem>.metrics.json`.

### 3.2 Sequential Execution Steps

Run all commands from the path where you clone this repository, with a virtual environment activated:

#### Step 1: Clean Feature Store & Quarantine Log (`data_ingest.py`)

```bash
python data_ingest.py
```

#### Step 2: Build 30-Feature Quarantined Dataset (`build_quarantine_features.py`)

```bash
python build_quarantine_features.py
```

#### Step 3: Run Streaming EDA (`eda_analysis.py`)

```bash
python eda_analysis.py
```

#### Step 4: Clone NVD Feed (optional) & Extract Primary CVSS v3.1 Vectors (`extract_vectors.py`)

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/fkie-cad/nvd-json-data-feeds feeds
git -C feeds sparse-checkout set CVE-2026
python extract_vectors.py --feeds feeds --features data/nvd_clean_feature_store.jsonl --out data/vectors.csv
```

#### Step 5: Evaluate Pipeline Architecture (`nvd_pipeline.py`)

```bash
python nvd_pipeline.py --features data/nvd_clean_feature_store.jsonl --vectors data/vectors.csv --out-dir results
```

#### Step 6: Train & Score on Held-Out Future Slice (`nvd_deploy.py`)

```bash
python nvd_deploy.py train --features data/nvd_clean_feature_store.jsonl --vectors data/vectors.csv --model model.joblib --holdout
python nvd_deploy.py score --model model.joblib --input holdout_test.jsonl --out results/holdout_scored.csv
```

#### Step 7: Train Final Model on All Labeled Data & Score Batch (`nvd_deploy.py`)

```bash
python nvd_deploy.py train --features data/nvd_clean_feature_store.jsonl --vectors data/vectors.csv --model model.joblib
python nvd_deploy.py score --model model.joblib --input data/nvd_quarantined_features.jsonl --out results/scored.csv
```


### 3.3 Key CLI Options (`nvd_deploy.py`)

* `train --features <path> --vectors <path> --model <path>`
* `--holdout`: Holds out a future slice to `holdout_test.jsonl` instead of fitting on all labeled records.
* `--test-frac` (default `0.3`) and `--gap` (default `300`): Fraction of records reserved for holdout/test and record gap separating train from test.
* `--blocks` (default `5`): Number of sequential time blocks for OOF generation.
* `--low-frac` (default `0.02`): Top fraction of OOF `P(LOW)` used to set `low_threshold`.
* `--auto-confidence` (default `0.8`): Minimum Stage 1 confidence required for `AUTO` routing (when not flagged as `LOW`).
* `score --model <path> --input <path.jsonl> --out <path.csv>`: Scores records with required columns (`description_en`, `cwe_primary`, `source_identifier`, and all `P.META` columns); evaluates metrics automatically if `target_severity` is present and writes `<out>.metrics.json` (or `<stem>.metrics.json` if customized).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---


## 4. Repository Structure

```text
vuln_classification_pipeline/
├── .git
├── data
│   ├── NVD_Severity_Ensemble_Build_Plan.txt
│   ├── NVD_Severity_Pipeline_Manual.txt
│   ├── nvdcve_2026.jsonl
│   └── quarantined_features.jsonl
├── feeds
├── build_quarantine_features.py
├── extract_vectors.py
├── nvd_deploy.py
├── nvd_pipeline.py
├── data_ingest.py
└── eda_analysis.py

```

*(Runtime execution also produces `data/nvd_clean_feature_store.jsonl`, `data/nvd_quarantine_log.jsonl`, `data/nvd_eda_report.json`, `data/vectors.csv`, `holdout_test.jsonl`, `model.joblib`, and `results/` artifacts such as `report.json`, `test_predictions.csv`, `holdout_scored.csv`, `holdout_scored.metrics.json`, `scored.csv`, and `scored.metrics.json`.)*

---

## 5. File Definitions

| Component / File | Clean Name / Role | Primary Responsibility | Key Inputs & Outputs |
| --- | --- | --- | --- |
| `data_ingest.py` | `data_ingest.py` (Stage 1: Ingestion & Hygiene) | Filters `nvdcve_2026.jsonl` (`71,264` lines), rejects `ERR_STATUS_REJECTED` (`993`) and records lacking primary CVSS v3.1 (`ERR_NO_PRIMARY_V31`, `58,581`), computes 30 clean features & audit fields, and logs quarantined records. | **In:** `data/nvdcve_2026.jsonl`<br><br>**Out:** `data/nvd_clean_feature_store.jsonl` (`11,690` rows), `data/nvd_quarantine_log.jsonl` (`59,574` rows) |
| `build_quarantine_features.py` | Quarantine Feature Extractor (Companion Utility) | Reads quarantined CVE IDs from `nvd_quarantine_log.jsonl`, matches them against `nvdcve_2026.jsonl`, and extracts the 30-column feature schema plus fallback severity bands (`_fallback_band`) for offline/quarantine evaluation. | **In:** `data/nvd_quarantine_log.jsonl`, `data/nvdcve_2026.jsonl`<br><br>**Out:** `data/quarantined_features.jsonl` / `data/nvd_quarantined_features.jsonl` (`59,574` rows) |
| `eda_analysis.py` | `eda_analysis.py` (Stage 2: Streaming EDA) | Runs single-pass streaming EDA across two passes: Pass 1 Global (`N = 11,690`) and Pass 2 Train Fold (`N = 9,353`, cutoff `2026-07-14`, 60-day buffer dropping `1,879` rows, test start `2026-09-12` with `458` rows). Computes non-parametric stats (`median`, `IQR`, `MAD`, `max`, `out_IQR`, `out_modZ`), Spearman correlation, and duplicate description clusters. | **In:** `data/nvd_clean_feature_store.jsonl`<br><br>**Out:** `data/nvd_eda_report.json` |
| `extract_vectors.py` | Vector Extractor (Stage 3: Target Extraction) | Reads the sparse local NVD feed clone (`feeds/`) for CVEs in the clean feature store, extracts primary CVSS v3.1 vectors and base scores, and checks alignment against `audit_base_score`. | **In:** `feeds/`, `data/nvd_clean_feature_store.jsonl`<br><br>**Out:** `data/vectors.csv` (`11,690` rows, `11,680` with primary v3.1 vector, `0.9990` score match) |
| `nvd_pipeline.py` | Core Ensemble & Time-Split Evaluator | Implements CVSS v3.1 formula verification, group-aware time splitting (with description deduplication and gap), expanding-block out-of-fold (OOF) generation, Stage 0 models (`A`, `B`, `C`), Stage 1 blend weight optimization + shrinkage, and Stage 2 `LOW` check evaluation. | **In:** `data/nvd_clean_feature_store.jsonl`, `data/vectors.csv`<br><br>**Out:** `results/test_predictions.csv`, `results/report.json` |
| `nvd_deploy.py` | Training Bundle & Batch Scoring CLI | Provides `train` (with optional `--holdout` writing `holdout_test.jsonl`) to fit final models on all labeled records and serialize `model.joblib`, plus `score` to score JSONL inputs into CSVs with ASCII summary tables and `<stem>.metrics.json` reports. | **In:** feature store + `vectors.csv` (train) or `model.joblib` + `.jsonl` (score)<br><br>**Out:** `model.joblib`, scored `.csv`, `<out_stem>.metrics.json` |


<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## 6. Domain & Data Findings

### 6.1 Ingestion & Class Imbalance (`N = 11,690`)

Out of `71,264` total lines in `nvdcve_2026.jsonl`:

* `58,581` records were quarantined for missing primary CVSS v3.1 (`ERR_NO_PRIMARY_V31`).
* `993` records were quarantined for rejected status (`ERR_STATUS_REJECTED`).
* `11,690` clean records remained (`59,574` total quarantined IDs).

Global class counts in `nvd_clean_feature_store.jsonl` (`N = 11,690`):

* `MEDIUM`: `5,314` (`45.46%`)
* `HIGH`: `4,319` (`36.95%`)
* `CRITICAL`: `1,857` (`15.89%`)
* `LOW`: `200` (`1.71%`)

### 6.2 Anomaly Flags, Heavy Tails, Collinearity & Duplicates

From `eda_analysis.py` / `nvd_eda_report.json`:

* **Anomaly flags (Pass 1 Global, `N = 11,690`):** `cna_disagreed` = `3,126` (`26.74%`), `missing_cwe` = `714` (`6.11%`), `short_desc` = `23` (`0.20%`), `is_configurations_empty` = `0` (`0.00%`, dead constant column).
* **Heavy-tailed numeric distributions:** Using median and interquartile range ($\text{IQR}$) / median absolute deviation ($\text{MAD}$), counts such as `num_vulnerable_cpe` (median `1.0`, IQR `2.0`, max `423`), `num_affected_products` (median `2.0`, IQR `1.0`, max `176`), and `num_references` (median `2.0`, IQR `3.0`, max `143`) exhibit severe right skew and high outlier counts.
* **Strong collinearity:** `desc_char_len` and `desc_word_count` have Spearman rank correlation $\rho = 0.990$ globally (`0.988` in the train fold).
* **Duplicate descriptions:** Across `11,690` global records, `336` rows share identical English descriptions across `121` clusters (with `20` groups carrying conflicting severity labels; in Pass 2 train fold `N = 9,353`, `228` rows across `84` clusters). Deduplicating across train/test boundaries prevents data leakage and optimistic evaluation.

### 6.3 CVSS v3.1 Metric Geometry & Severity Bands

CVSS v3.1 base severity is determined by the base score $S \in [0.0, 10.0]$:

* $S = 0.0 \implies \text{NONE}$
* $0.1 \le S \le 3.9 \implies \text{LOW}$
* $4.0 \le S \le 6.9 \implies \text{MEDIUM}$
* $7.0 \le S \le 8.9 \implies \text{HIGH}$
* $9.0 \le S \le 10.0 \implies \text{CRITICAL}$

Across the eight CVSS v3.1 base metrics—Attack Vector ($\text{AV}$), Attack Complexity ($\text{AC}$), Privileges Required ($\text{PR}$), User Interaction ($\text{UI}$), Scope ($\text{S}$), Confidentiality ($\text{C}$), Integrity ($\text{I}$), and Availability ($\text{A}$)—there are $2,592$ valid metric combinations. Exploitability (easy exploit: network vector, low complexity, no privileges, no user interaction) and the count of `HIGH` impact metrics ($\text{C}, \text{I}, \text{A}$) strongly separate `MEDIUM`, `HIGH`, and `CRITICAL`. `LOW` occupies a narrow low-impact/harder-exploit corner adjacent to `MEDIUM` with poor separation in raw text space (silhouette $\approx 0.03$), and roughly $30\%$ of records fall within $0.5$ score points of a band boundary.

---

## 7. Pipeline Architecture & Mathematical Formulation

### 7.1 Temporal Split & Out-of-Fold (OOF) Protocol

Records are ordered chronologically by `published` timestamp. Let $t_{\text{test}}$ mark the start of the held-out test window (default `test_frac = 0.3` after removing descriptions seen in training, separated by a `gap = 300` record buffer so near-simultaneous disclosures do not leak across the boundary).

Within the training frame of size $N_{\text{fit}}$, records are partitioned into $B$ sequential blocks ($B = 5$ by default, indexed $b \in \{0, 1, \dots, B-1\}$). For each target block $i \in \{1, \dots, B-1\}$, base representations and models are fit strictly on earlier blocks $\{0, \dots, i-1\}$ and evaluated out-of-fold on block $i$, yielding stacked feature matrix $X_C$ and OOF probability predictions $P^{(A)}, P^{(B)}, P^{(C)} \in [0, 1]^{N_{\text{oof}} \times 4}$ aligned to class order $\mathcal{C} = (\text{LOW}, \text{MEDIUM}, \text{HIGH}, \text{CRITICAL})$.

### 7.2 Stage 0 Base Models

1. **Model A (Text Logistic Regression):** Logistic regression trained on word (1–2) and character (3–5) TF-IDF features of `description_en`, outputting 4-class probabilities $p^{(A)}_x \in \Delta^3$.
2. **Model B (CVSS-Metric Route):** Eight per-metric classifiers estimate conditional metric probabilities $\hat{q}_{x,m}(v_m)$ for each metric $m \in \{\text{AV}, \text{AC}, \text{PR}, \text{UI}, \text{S}, \text{C}, \text{I}, \text{A}\}$ and valid state $v_m$. For each of the $K = 2,592$ valid metric vectors $\mathbf{v}_k = (v_{k,1}, \dots, v_{k,8})$, its joint probability under conditional independence across metrics is:

$$P(\mathbf{V} = \mathbf{v}_k \mid x) = \prod_{m=1}^{8} \hat{q}_{x,m}(v_{k,m})$$

Applying the exact CVSS v3.1 base score function $f_{\text{CVSS3.1}}(\mathbf{v}_k)$ and band mapping $\beta(\cdot) \in \mathcal{C}$ sums probability mass into each severity class $c \in \mathcal{C}$:

$$p^{(B)}_{x,c} = \sum_{k=1}^{2592} \mathbb{I}\!\left[\beta\!\left(f_{\text{CVSS3.1}}(\mathbf{v}_k)\right) = c\right] \prod_{m=1}^{8} \hat{q}_{x,m}(v_{k,m})$$

In particular, the `LOW` probability from the metric route is $p^{(B)}_{x,\text{LOW}}$, exposed at inference time as `p_low_check`.

3. **Model C (Attribute Stack):** A gradient-boosted tree classifier (`tree_stack`) trained on concatenated base signals $X_C$ (Model A probabilities, metric-route outputs, log1p-transformed structural/CPE/reference counts, text-cue flags, and out-of-fold target-encoded `cwe_primary` and `source_identifier` profiles plus neighbor features).

### 7.3 Stage 1 Blend Weight Optimization & Shrinkage

Non-negative simplex weights $\mathbf{w}^* = (w_A^*, w_B^*, w_C^*)$ with $w_m^* \ge 0$ and $\sum_{m} w_m^* = 1$ are selected on a grid over OOF blocks `first_w` through $B-1$ (default blocks 3 and 4) by minimizing multi-class log-loss:

$$\mathbf{w}^* = \arg\min_{\mathbf{w} \in \Delta^2} \left[ -\frac{1}{N_v} \sum_{i=1}^{N_v} \sum_{c=0}^{3} y_{i,c} \log\!\left(\operatorname{clip}\!\left(\sum_{m \in \{A,B,C\}} w_m p^{(m)}_{i,c},\, 10^{-6},\, 1.0\right)\right) \right]$$

To prevent overfitting validation blocks (which occurred when tuning directly on macro-F1), $\mathbf{w}^*$ is shrunk $30\%$ toward uniform weights $\frac{1}{3}\mathbf{1}$:

$$\mathbf{w} = 0.7\,\mathbf{w}^* + 0.3 \cdot \frac{1}{3}\mathbf{1} = 0.7\,\mathbf{w}^* + 0.1\,\mathbf{1}$$

The blended 4-class probability vector is:

$$\mathbf{p}^{(4)}_x = w_A \mathbf{p}^{(A)}_x + w_B \mathbf{p}^{(B)}_x + w_C \mathbf{p}^{(C)}_x$$

In **Stage 1**, `LOW` and `MEDIUM` are merged into a single `MEDIUM-or-below` probability:

$$\mathbf{p}^{(3)}_x = \begin{bmatrix} p^{(4)}_{x,\text{LOW}} + p^{(4)}_{x,\text{MEDIUM}}, & p^{(4)}_{x,\text{HIGH}}, & p^{(4)}_{x,\text{CRITICAL}} \end{bmatrix}$$

The Stage 1 prediction and confidence are:

$$\hat{y}^{(1)}_x = \arg\max_{c \in \{\text{MEDIUM}, \text{HIGH}, \text{CRITICAL}\}} p^{(3)}_{x,c}, \qquad \text{conf}(x) = \max_{c \in \{\text{MEDIUM}, \text{HIGH}, \text{CRITICAL}\}} p^{(3)}_{x,c}$$

### 7.4 Stage 2 `LOW` Check & Triage Decision Policy

A fixed threshold $\tau_{\text{low}}$ is set at the $(1 - \alpha_{\text{low}})$ quantile of OOF metric-route `LOW` probabilities (default `low_frac` $\alpha_{\text{low}} = 0.02$, giving $\tau_{\text{low}} = 0.0865$ in the `--holdout` run and $\tau_{\text{low}} = 0.1075$ in the full 11,680-record training run):

$$\text{flag}_{\text{low}}(x) = \mathbb{I}\!\left[p^{(B)}_{x,\text{LOW}} \ge \tau_{\text{low}}\right]$$

In `nvd_deploy.py` (`score_records`), final class and routing actions are assigned as:

$$\hat{y}_{\text{final}}(x) = \begin{cases} \text{LOW}, & \text{if } \text{flag}_{\text{low}}(x) = 1 \\ \hat{y}^{(1)}_x, & \text{otherwise} \end{cases}$$

$$\text{action}(x) = \begin{cases} \text{REVIEW: possible LOW}, & \text{if } \text{flag}_{\text{low}}(x) = 1 \\ \text{AUTO}, & \text{if } \text{flag}_{\text{low}}(x) = 0 \text{ and } \text{conf}(x) \ge \tau_{\text{auto}} \\ \text{REVIEW: low confidence}, & \text{otherwise} \end{cases}$$

where $\tau_{\text{auto}}$ defaults to `0.8` (`--auto-confidence`).

<p align="right">(<a href="#readme-top">back to top</a>)</p>


---

## 8. Experiments & Evaluation Results

### 8.1 Vector Extraction & CVSS Formula Verification

* Running `extract_vectors.py` against `feeds/` for `11,690` feature-store rows matched `11,680` records with a primary CVSS v3.1 vector (`10` records lacked a primary v3.1 vector) and achieved `0.9990` agreement with `audit_base_score`.
* `nvd_pipeline.py` and `nvd_deploy.py` verified exact reproduction (`1.0000` on `3,000` sampled rows) of NVD base scores using the CVSS v3.1 formula.

### 8.2 Time-Split Pipeline Evaluation (`nvd_pipeline.py` / `results/report.json`)

Evaluated on `n_train = 7,875` and `n_test = 3,178` (after removing duplicate descriptions and applying the gap), with log-loss-optimal weights `(0.1, 0.5, 0.4)` shrunk to `weights_ABC = [0.17, 0.45, 0.38]`:

| Configuration / Model | 4-Class Acc | 4-Class Macro-F1 | Notes / Per-Class Recall |
| --- | --- | --- | --- |
| Model A: Text LR (4-class) | `0.576` | `0.419` | Recall: `LOW` `0.03`, `MEDIUM` `0.61`, `HIGH` `0.62`, `CRITICAL` `0.42` |
| Model B: Metric Route (4-class) | `0.622` | `0.453` | Recall: `LOW` `0.00`, `MEDIUM` `0.60`, `HIGH` `0.72`, `CRITICAL` `0.52` |
| Model C: Attribute Stack (4-class) | `0.524` | `0.426` | Recall: `LOW` `0.25`, `MEDIUM` `0.49`, `HIGH` `0.54`, `CRITICAL` `0.64` |
| Blend (4-class, no `LOW` check) | `0.620` | `0.452` | Recall: `LOW` `0.00`, `MEDIUM` `0.60`, `HIGH` `0.70`, `CRITICAL` `0.56` |
| **Stage 1 (3-class)** | `0.646` (3-class) | `0.614` (3-class) | Recall: `MEDIUM` `0.68`, `HIGH` `0.64`, `CRITICAL` `0.55` |
| **Full Pipeline (`LOW` check top 2%)** | `0.623` | `0.497` | Recall: `LOW` `0.16`, `MEDIUM` `0.65`, `HIGH` `0.64`, `CRITICAL` `0.55`; `64` flagged (`0.188` precision of `76` `LOW` test rows) |

Selective confidence coverage on the time-split test set (`results/report.json`):

* $\text{conf} \ge 0.5$: covers `0.653` of records, accuracy `0.722`
* $\text{conf} \ge 0.6$: covers `0.424` of records, accuracy `0.816`
* $\text{conf} \ge 0.7$: covers `0.276` of records, accuracy `0.884`
* $\text{conf} \ge 0.8$: covers `0.162` of records, accuracy `0.938`
* $\text{conf} \ge 0.9$: covers `0.083` of records, accuracy `0.970`

### 8.3 Held-Out Deployment Check (`holdout_scored.metrics.json`, `N = 3,178`)

Training `model.joblib` with `--holdout` (`7,875` fit records, `3,178` held-out in `holdout_test.jsonl`, `weights_ABC = [0.17, 0.45, 0.38]`, `low_threshold = 0.0865`) and scoring `holdout_test.jsonl`:

* **Actions:** `REVIEW: low confidence` = `2,518` (`79.2%`), `AUTO` = `578` (`18.2%`), `REVIEW: possible LOW` = `82` (`2.6%`).
* **Overall metrics (`3,178 / 3,178` labeled):** 4-class accuracy `0.6193`, 4-class macro-F1 `0.4908`, 3-class accuracy `0.6460`, 3-class macro-F1 `0.6140`, `AUTO` 3-class accuracy `0.9291` (`18.19%` share), `LOW` precision `0.1463`, `LOW` recall `0.1579` (`76` `LOW` support).
* **4-class per-class breakdown:**
* `LOW` (support `76`, pred `82`): precision `0.1463`, recall `0.1579`, F1 `0.1519`
* `MEDIUM` (support `1,394`, pred `1,237`): precision `0.7259`, recall `0.6442`, F1 `0.6826`
* `HIGH` (support `1,278`, pred `1,342`): precision `0.6110`, recall `0.6416`, F1 `0.6260`
* `CRITICAL` (support `430`, pred `517`): precision `0.4603`, recall `0.5535`, F1 `0.5026`



### 8.4 Full Training & Quarantined Batch Scoring (`scored.metrics.json`, `N = 59,574`)

Fitting `model.joblib` on all `11,680` labeled records (`weights_ABC = [0.17, 0.59, 0.24]`, `low_threshold = 0.1075`) and scoring `data/nvd_quarantined_features.jsonl` (`59,574` records; `56,136` with valid labels):

* **Actions:** `REVIEW: low confidence` = `45,519` (`76.4%`), `AUTO` = `13,472` (`22.6%`), `REVIEW: possible LOW` = `583` (`1.0%`).
* **Overall metrics (`56,136` labeled rows):** 4-class accuracy `0.5206`, 4-class macro-F1 `0.3981`, 3-class accuracy `0.5511`, 3-class macro-F1 `0.5206`, `AUTO` 3-class accuracy `0.6450` (`20.49%` share), `LOW` precision `0.1958`, `LOW` recall `0.0483` (`577` flagged out of `2,339` `LOW` support).
* **4-class per-class breakdown:**
* `LOW` (support `2,339`, pred `577`): precision `0.1958`, recall `0.0483`, F1 `0.0775`
* `MEDIUM` (support `21,887`, pred `18,980`): precision `0.5880`, recall `0.5099`, F1 `0.5462`
* `HIGH` (support `24,982`, pred `26,160`): precision `0.5525`, recall `0.5786`, F1 `0.5652`
* `CRITICAL` (support `6,928`, pred `10,419`): precision `0.3357`, recall `0.5049`, F1 `0.4033`



The drop from `0.9291` (`AUTO` 3-class accuracy on held-out 2026 records) to `0.6450` on the `59,574` quarantined records illustrates distribution/regime shift when scoring records previously excluded for lacking primary CVSS v3.1 vectors or rejected status, where `LOW` recall is especially low (`0.0483`) and `CRITICAL` predictions are over-issued (`10,419` predicted vs. `6,928` actual).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## 9. Design Trade-Offs, Limitations & Future Directions

### 9.1 Trade-Offs, Limitations & Rejected Alternatives

* **Strict Leakage Prevention:** `audit_base_score` (100% deterministic mapping to severity band) and `audit_cna_disagreement` are excluded from model feature matrices $X$ and used solely for audit/verification. Vector fields are used exclusively as training labels. All encoders, scalers, CWE/source profiles, and blend weights are fit on training splits/blocks only.
* **Short Temporal Window:** The dataset covers 10 months of 2026 (`2026-01-01` to `2026-10-08`), so temporal drift claims are bounded to this window.
* **`LOW` Class Scarcity:** With only `200` `LOW` examples globally (`1.71%`) and `76` in the time-split test set, `LOW` precision/recall estimates have wide variance and are designed as an analyst review flag (`REVIEW: possible LOW`) rather than an autonomous class label.
* **Explored, Deferred & Rejected Ideas:** Topological Mapper density features were deferred in favor of simpler neighbor/distance features; association rules (such as `CWE-416` `HIGH` patterns) were kept for explanation rather than classification; anomaly/outlier detectors for `LOW` were rejected (AUC `0.37`–`0.59`, as `LOW` sits inside `MEDIUM` rather than as an outer anomaly); bag-boosting for `LOW`/`CRITICAL` showed no ranking gain; and continuous score regression followed by thresholding was rejected (`0.369` macro-F1 vs. `0.399` direct classification).
* **Pickle Trust Warning:** `model.joblib` is serialized via `joblib` (pickle). Load only bundles created in a trusted environment.

### 9.2 Planned Improvements & Future Directions

* **Stronger Metric Models:** Build joint or higher-capacity tree models for impact metrics (`C`, `I`, `A`) and privileges required (`PR`) rather than relying solely on independent classifiers.
* **Targeted `LOW` Leakage Reduction:** Route low-confidence `HIGH` predictions that lack strong impact cues into `LOW` review to reduce `LOW` records leaking into `HIGH` at Stage 1.
* **Multi-Year Data & Time Decay:** Evaluate expanding beyond 2026 into earlier NVD history (`2002`–`2025`) with time-decay sample weighting or bounded lookback windows to balance `LOW` sample count against historical drift.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## References

-  Manjunatha A, K. Kota, A. S. Babu, and S. V. Sree Vivek, “CVE Severity Prediction From Vulnerability Description - A Deep Learning Approach,” *Procedia Computer Science*, vol. 235, pp. 3105–3117, 2024.
- T. H. M. Le, B. Sabir, and M. A. Babar, "Automated software vulnerability assessment with concept drift," in *Proc. 16th Int. Conf. Mining Software Repositories (MSR)*, Montreal, QC, Canada, May 2019, pp. 371–382.
- National Institute of Standards and Technology, “National Vulnerability Database: Vulnerability API”, https://nvd.nist.gov/developers/vulnerabilities.
- FIRST, “Common Vulnerability Scoring System v3.1,” https://www.first.org/cvss/v3.1/specification-document. 
- National Institute of Standards and Technology, “National Vulnerability Database”, https://nvd.nist.gov/
- The MITRE Corp., "Common Weakness Enumeration (CWE)," 2026, https://cwe.mitre.org/

---

## Contributors  

<p align="left">
  <a href="https://github.com/Harbinger7-7" title="Anand Raj">
    <img src="https://wsrv.nl/?url=github.com/Harbinger7-7.png&w=60&h=60&fit=cover&mask=circle" width="60" height="60" alt="Collaborator 1" />
  </a>
  <a href="https://github.com/mfarhanz" title="Farhan Zia">
    <img src="https://wsrv.nl/?url=github.com/mfarhanz.png&w=60&h=60&fit=cover&mask=circle" width="60" height="60" alt="Collaborator 2" />
  </a>
  <a href="https://github.com/albottt" title="Albin John Johny">
    <img src="https://wsrv.nl/?url=github.com/albottt.png&w=60&h=60&fit=cover&mask=circle" width="60" height="60" alt="Collaborator 3" />
  </a>
  <a href="https://github.com/EDBOZY" title="Ben Tom Abey">
    <img src="https://wsrv.nl/?url=github.com/EDBOZY.png&w=60&h=60&fit=cover&mask=circle" width="60" height="60" alt="Collaborator 3" />
  </a>
</p>

---

## License

MIT
