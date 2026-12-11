"""Aggregate the post hoc MSP / energy runs (plan: msp_plan.md)."""
import json, glob, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

W = os.environ.get('CS_WORKDIR', '.')
C = W + '/.cache/'
OUT = W + '/results/tables/'
os.makedirs(OUT, exist_ok=True)
DS = {'TON_IoT': (C + 'results_v4/msp/', C + 'results_v4/final/', 75, ['ddos', 'scanning', 'injection', 'xss', 'password', 'backdoor']),
      'CICIoT2023': (C + 'results_cic/msp/', C + 'results_cic/main/', 30, ['volumetric', 'mirai', 'recon', 'spoofing', 'web', 'bruteforce'])}
METH = ['feddtl', 'local', 'fedavg', 'fedprox', 'fedavg_union', 'fedproto', 'central']
SCORES = ['clf', 'fused', 'msp', 'energy', 'msp_or', 'energy_or']


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def wil(d):
    d = np.asarray(d)
    if np.allclose(d, 0): return 1.0
    return float(wilcoxon(d, zero_method='zsplit', alternative='two-sided').pvalue)


tabs, tests, gate = [], [], []
for ds, (new, old, R, folds) in DS.items():
    rows = []
    for f in glob.glob(new + '*.json'):
        A = json.load(open(f))
        rows += [r for r in A if r['round'] == R]
        Bd = {(r['method'], r['client'], r['score'], r['round']): r for r in json.load(open(old + os.path.basename(f)))}
        for r in A:
            if r['score'] in ('clf', 'rec', 'fused'):
                b = Bd[(r['method'], r['client'], r['score'], r['round'])]
                gate.append(max(abs(r[m] - b[m]) for m in ('zd_dr@1', 'zd_auroc', 'fpr_test', 'known_f1')))
    df = pd.DataFrame(rows)
    df = df[df.fam.isin(folds) & df.score.isin(SCORES)]
    print(ds, 'cells', df.groupby(['method']).seed.nunique().to_dict(), 'folds', df.fam.nunique())
    fold = df.groupby(['method', 'score', 'fam', 'seed'])[['zd_dr@1', 'zd_pauc1', 'zd_auroc', 'fpr_test']].mean() \
             .groupby(['method', 'score', 'fam']).mean()
    mean = fold.groupby(['method', 'score']).mean().reset_index()
    mean.insert(0, 'dataset', ds); tabs.append(mean)
    piv = fold['zd_dr@1'].unstack('fam')
    # (1) new score vs own fused, Holm over methods
    for s in ['msp', 'energy', 'msp_or', 'energy_or']:
        ps, rec = [], []
        for m in METH:
            d = piv.loc[(m, s)].values - piv.loc[(m, 'fused')].values
            ps.append(wil(d)); rec.append(dict(dataset=ds, test='score_vs_fused', score=s, method=m, comparator='fused',
                                               mean_diff=d.mean(), folds_higher=int((d > 0).sum()), p=ps[-1]))
        for r, a in zip(rec, holm(ps)): r['p_holm'] = a
        tests += rec
    # (2) FedDTL vs others under msp and energy, Holm over six comparators
    for s in ['msp', 'energy']:
        ps, rec = [], []
        for m in METH[1:]:
            d = piv.loc[('feddtl', s)].values - piv.loc[(m, s)].values
            ps.append(wil(d)); rec.append(dict(dataset=ds, test='feddtl_vs', score=s, method='feddtl', comparator=m,
                                               mean_diff=d.mean(), folds_higher=int((d > 0).sum()), p=ps[-1]))
        for r, a in zip(rec, holm(ps)): r['p_holm'] = a
        tests += rec
T = pd.concat(tabs); X = pd.DataFrame(tests)
T.to_csv(OUT + 'msp_energy_means.csv', index=False); X.to_csv(OUT + 'msp_energy_tests.csv', index=False)
print('gate: compared', len(gate), 'cells; max abs difference', max(gate))
pd.set_option('display.width', 200)
print(T.pivot_table(index=['dataset', 'method'], columns='score', values='zd_dr@1').round(3))
print(T.pivot_table(index=['dataset', 'method'], columns='score', values='fpr_test').round(3))
print(T.pivot_table(index=['dataset', 'method'], columns='score', values='zd_pauc1').round(3))
print(X.round(3).to_string())
