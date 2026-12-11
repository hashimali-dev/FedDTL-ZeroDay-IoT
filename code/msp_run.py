"""Post hoc MSP and energy baselines (Dec 2026): re-run E1 exactly, adding classifier-based OOD scores.

Scores added to every neural method with a class head (T = 1):
  msp      = 1 - max_c softmax(logits)_c                      (higher = more anomalous)
  energy   = -logsumexp(logits)                                (higher = more anomalous)
  msp_or   = msp    + 2   * 1[argmax != benign]               (alarm if predicted attack OR msp above threshold)
  energy_or= energy + 1e6 * 1[argmax != benign]               (same rule for energy)
Thresholds follow the paper's rule: 99th percentile of the client's validation benign scores.
The OR composites equal "predicted attack OR score > tau" whenever fewer than 1% of validation benign
records are predicted as attacks; otherwise the threshold falls inside the attack-predicted band.
Usage: python msp_run.py DATASET WORKER NWORKERS [pilot]
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch

NEURAL = ['local', 'fedavg', 'fedprox', 'fedavg_union', 'fedproto', 'feddtl', 'central']


def patch(fedzd2):
    orig = fedzd2.nn_scores

    @torch.no_grad()
    def nn_scores_ext(net, X):
        z, lg, rc = net(torch.from_numpy(X))
        out = orig(net, X)
        p = torch.softmax(lg, 1)
        msp = (1 - p.max(1).values).numpy().astype(np.float64)
        en = (-torch.logsumexp(lg, 1)).numpy().astype(np.float64)
        pa = (lg.argmax(1) != 0).numpy().astype(np.float64)
        out.update(msp=msp, energy=en, msp_or=msp + 2 * pa, energy_or=en + 1e6 * pa)
        return out
    fedzd2.nn_scores = nn_scores_ext


def jobs(ds, pilot):
    if ds == 'ton':
        fams, R = ['ddos', 'scanning', 'injection', 'xss', 'password', 'ransomware', 'backdoor'], 75
    else:
        fams, R = ['volumetric', 'mirai', 'recon', 'spoofing', 'web', 'bruteforce'], 30
    if pilot:
        fams, seeds = (['xss'] if ds == 'ton' else ['recon']), [0]
    else:
        seeds = range(5)
    J = []
    for seed in seeds:
        for fam in fams:
            for m in NEURAL:
                J.append(('main', fam, seed, 0.5, [m], R, 0.003, 0.01, [20, R], False))
    return J


if __name__ == '__main__':
    ds, i, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    pilot = len(sys.argv) > 4
    torch.set_num_threads(1)
    if ds == 'cic':
        import fedzd_cic as fc
        fc.install(with_iat=False, res_sub="results_cic/")
    import fedzd2
    patch(fedzd2)
    sub = 'msp_pilot' if pilot else 'msp'
    fedzd2.run_jobs(jobs(ds, pilot)[i::n], f"{ds}w{i}", sub)
