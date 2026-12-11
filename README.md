# FedDTL zero-day evaluation: code and results

Code and result tables for the paper
"A Leakage-Controlled Evaluation of Federated Deep Transfer Learning for Zero-Day Intrusion Detection in Heterogeneous IoT Networks"
(H. A. Hashim, University of Alkafeel). Every number in the paper can be regenerated from this repository and the two public datasets.

## Data (not included)

The datasets are not redistributed here; obtain them from their authors.

- **TON_IoT** network release, `Train_Test_Network.csv`
  (SHA-256 `4c582e07e55364c96877cd2b9b9ec848d46c9597ca661641c6d7424831e459b7`).
- **CICIoT2023** per-attack CSV release from the Canadian Institute for Cybersecurity (registration required).
  Per-file SHA-256 hashes are in `tables/cic_prep_stats.json`. Large traffic types use their first file only (paper, Section 5.1).

Place them under `<work>/.cache/` as `ton_iot_train_test_network.csv` and `cic_raw/<type>/*.csv`, and set `CS_WORKDIR=<work>`.

## Code

| File | Role |
| --- | --- |
| `code/fedzd.py` | TON_IoT preparation (leakage controls, deduplication, views), models, original 20-round runs |
| `code/fedzd2.py` | budget selection (E0), main zero-day protocol (E1) and cross-view test (E3) on TON_IoT, metrics |
| `code/fedzd_cic.py` | CICIoT2023 preparation, including the IAT, window re-aggregation and no-Number variants |
| `code/cic_jobs.py`, `code/cic_analysis.py` | CICIoT2023 runs and statistics |
| `code/fedzd6.py`, `code/jobs6.py`, `code/analysis_v6.py` | post hoc analyses: cross-testbed federation (E4), ablations, label skew, window test |
| `code/plan_v6.md`, `code/plan_v6.sha256` | plan for the post hoc analyses and the hashes recorded before those runs |
| `code/msp_run.py`, `code/msp_gate.py`, `code/msp_analysis.py` | post hoc MSP and energy baselines: exact re-run of E1 with logit-based scores, reproducibility check, statistics |
| `code/msp_diag.py`, `code/msp_diag_analysis.py` | diagnostic re-run (seed 0): share of records predicted as an attack class |
| `code/msp_plan.md`, `code/msp_plan.sha256` | plan for the MSP and energy analysis, recorded before its results were inspected |

Python 3.11, PyTorch (CPU), scikit-learn, pandas, scipy and statsmodels; `environment.lock.json` lists the exact versions.

Typical use: `python code/cic_jobs.py <i> <n> main 30 0.003 0.01` (CICIoT2023 E1, worker `i` of `n`),
`python code/jobs6.py <stage> <i> <n>` for the post hoc stages, and `python code/msp_run.py <ton|cic> <i> <n>` for the MSP and energy re-runs,
followed by the matching analysis script.

## Results

`tables/` holds the tables behind the paper (`v4_*` TON_IoT, `cic_*` CICIoT2023, `pooled_*` both datasets, `v6_*` post hoc analyses, `msp_energy_*` MSP and energy baselines);
`figures/` holds the five figures.

## Licence

MIT (see `LICENSE`). The datasets keep their own licences and terms of use.
