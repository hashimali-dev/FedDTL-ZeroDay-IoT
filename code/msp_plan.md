# Post hoc MSP and energy baselines: analysis plan (written before any MSP/energy result was inspected)

Requested by an (internal, simulated) referee report on 11 December 2026. Labelled post hoc in the paper.

Runs: E1 re-run exactly (fedzd2.run_cell, same seeds 0-4, folds, budgets: TON_IoT 75 rounds, CICIoT2023 30 rounds,
lr 3e-3, lambda 0.01) for the seven neural methods with a class head: local, fedavg, fedprox, fedavg_union,
fedproto, feddtl, central. FedAE has no class head: N/A.
Gate: classifier, reconstruction and fused metrics of every re-run must equal the saved E1 results
(pilot on one fold/seed per dataset: 2016 values, max abs difference 0). If any differs, report it.

Scores (T = 1): msp = 1 - max softmax; energy = -logsumexp(logits); msp_or and energy_or alarm on a
predicted attack class OR on the score (composites msp + 2*1[pred attack], energy + 1e6*1[pred attack]).
Threshold: 99th percentile of each client's validation benign scores (paper rule).

Aggregation: as Tables 4 and 8: mean over six clients, then over five seeds -> one value per method and fold;
TON_IoT reported over the six folds other than ransomware, CICIoT2023 over six folds.
Metrics: ZD-DR@1% (primary), pAUC1% (McClish), AUROC, realised test FPR.

Tests (two-sided Wilcoxon signed-rank on fold-level means, zero differences split, Holm):
 (1) per dataset and per new score, each method's new score vs its own fused score; Holm over the 7 methods.
 (2) per dataset, FedDTL vs each of the other six methods under msp and under energy; Holm over the 6.
All results are reported whatever their direction.
