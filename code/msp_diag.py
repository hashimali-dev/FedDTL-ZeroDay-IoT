"""Diagnostic for the post hoc MSP/energy analysis (seed 0, all folds): share of records whose predicted class is an attack,
for validation benign, test benign and held-out-family test records, per method and client.
Usage: python msp_diag.py DATASET WORKER NWORKERS"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import msp_run


def patch_metrics(fedzd2):
    orig = fedzd2.metrics

    def metrics_ext(s_val, yv, s_test, y_test, fam_idx, excluded_idx):
        out = orig(s_val, yv, s_test, y_test, fam_idx, excluded_idx)
        if np.min(s_val) >= 5:          # the 'pa' score: 5 + 1[predicted attack]
            pv, pt = s_val - 5, s_test - 5
            fm = np.isin(y_test, fam_idx)
            out.update(pa_val_benign=float(pv[yv == 0].mean()), pa_test_benign=float(pt[y_test == 0].mean()),
                       pa_test_family=float(pt[fm].mean()))
        return out
    fedzd2.metrics = metrics_ext


if __name__ == '__main__':
    ds, i, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    torch.set_num_threads(1)
    if ds == 'cic':
        import fedzd_cic as fc
        fc.install(with_iat=False, res_sub="results_cic/")
    import fedzd2
    msp_run.patch(fedzd2)
    inner = fedzd2.nn_scores

    @torch.no_grad()
    def with_pa(net, X):
        out = inner(net, X)
        out['pa'] = 5 + (out['msp_or'] >= 2).astype(np.float64)
        return out
    fedzd2.nn_scores = with_pa
    patch_metrics(fedzd2)
    J = [j for j in msp_run.jobs(ds, False) if j[2] == 0]
    J = [(e, f, s, a, m, R, lr, lam, [R], sv) for (e, f, s, a, m, R, lr, lam, ck, sv) in J]
    fedzd2.run_jobs(J[i::n], f"{ds}d{i}", 'msp_diag')
