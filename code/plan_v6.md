# v6 analysis plan (fixed before any v6 run; post hoc to the main E0–E3 results)

All v6 runs use train_fl6 (per-client batch-order streams and initialisation). Run matrix: jobs6.py and
fedzd6.x_jobs(). Everything below is labelled post hoc / exploratory in the paper.

## E4 cross-testbed federation (fedzd6.run_x)
- Clients: T1–T3 = TON_IoT (75 features), C1–C3 = CICIoT2023 (38 features); Dirichlet(0.5) partition within testbed.
- Labels: benign, recon (TON scanning, CIC recon), web (TON XSS + injection, CIC web), bruteforce (TON password,
  CIC brute force), spoofing (TON MITM, CIC spoofing). Excluded: TON DDoS, DoS, ransomware, backdoor; CIC DDoS,
  DoS, Mirai (window confound). Benign is testbed-specific; thresholds per client.
- Config fixed a priori: 50 rounds, lr 3e-3, lambda 0.01 (no tuning on E4).
- Conditions per family: both (held out at all six), ton_only, cic_only, perm_ton_only (CIC attack labels deranged),
  pos_t1 (held out at T1 and all CIC clients; T2, T3 labelled).
- Primary quantity: transfer gain = ZD-DR@1% (fused) on the held-out side under {ton_only | cic_only} minus under both,
  for FedDTL and FedProto, per family and side (8 fold-sides), averaged over 3 seeds. Test: sign-flip permutation
  over the 8 fold-sides (two-sided). Controls: perm_ton_only gain should be ~0 if any gain is label-driven;
  pos_t1 FedAvg gain on T1 shows whether transfer is detectable at all in this setup.
- Descriptive: all methods under 'both'.

## Ablations (abl_ton, abl_cic; final configurations; 3 seeds; 6 folds per dataset)
- FedDTL (lambda 0.01) vs lambda 0, backbone-only sharing (feddtl_bbonly), FedProto (no shared layers).
- Report mean difference over folds and Wilcoxon over 6 folds per dataset; no correction claims beyond Holm over the
  three ablations per dataset.
- RNG check: FedDTL and Local under train_fl6 vs E1 (same seeds 0–2) on CICIoT2023.

## Alpha sweep (CICIoT2023; alpha 0.1, 0.5, 5; FedDTL, FedProx, Local; 3 seeds): descriptive.

## Window test (CICIoT2023; folds DDoS+DoS and Mirai; Local, FedAvg, FedProx, FedDTL, RF+AE, centralised; 3 seeds)
- win: benign and window-10 attack types re-aggregated into pseudo-100-packet windows (10 consecutive rows; exact
  aggregates only; Std, Variance, Tot size dropped everywhere).
- nonum: original data without Number.
- Quantity: six-method mean ZD-DR@1% per fold vs E1 (seeds 0–2). A drop of more than 0.20 on a fold is read as the
  window size driving detection there; a smaller drop as the families being separable without it.
