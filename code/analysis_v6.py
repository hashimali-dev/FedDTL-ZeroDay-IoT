"""Analysis of the v6 runs as fixed in plan_v6.md (all post hoc to the main results)."""
import json, glob, os, itertools
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

W = os.environ.get("CS_WORKDIR", ".")
R6 = W + "/.cache/results_v6/"; T = W + "/results/tables/"
TON_F6 = ['ddos', 'scanning', 'injection', 'xss', 'password', 'backdoor']
CIC_F6 = ['volumetric', 'mirai', 'recon', 'spoofing', 'web', 'bruteforce']
PRIM = {'rf': 'clf', 'iforest': 'rec', 'fedae': 'rec'}


def load(path):
    rows = []
    for f in glob.glob(path + "*.json"): rows += json.load(open(f))
    return pd.DataFrame(rows)


def prim(df):
    return df[[PRIM.get(m, 'fused') == s for m, s in zip(df.method, df.score)]]


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for r, i in enumerate(o): run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj


def fold_means(df, keys=('variant', 'fam')):
    return prim(df).groupby(list(keys) + ['seed'])['zd_dr@1'].mean().groupby(list(keys)).mean()


def signflip_p(d, n=200000, seed=0):
    d = np.asarray(d); rng = np.random.default_rng(seed); obs = abs(d.mean())
    if len(d) <= 16:
        sims = np.array([abs((d * np.array(s)).mean()) for s in itertools.product([-1, 1], repeat=len(d))])
        return float((sims >= obs - 1e-12).mean())
    sims = np.abs((d * rng.choice([-1, 1], (n, len(d)))).mean(1)); return float(((sims >= obs - 1e-12).sum() + 1) / (n + 1))


def ablations():
    out = []
    for ds, sub, F in [('TON_IoT', 'ton/runs/', TON_F6), ('CICIoT2023', 'cic/runs/', CIC_F6)]:
        d = load(R6 + sub); d = d[(d.exp == 'abl') & (d.alpha == 0.5)]
        d['variant'] = np.where((d.method == 'feddtl') & (d.lam == 0.0), 'feddtl_lam0', d.method)
        fm = fold_means(d).unstack('fam')[F]
        print(ds, "\n", fm.round(3).assign(mean=fm.mean(1)).to_string())
        rows = []
        for v in ['feddtl_lam0', 'feddtl_bbonly', 'fedproto']:
            dd = (fm.loc['feddtl'] - fm.loc[v]).values
            rows.append(dict(dataset=ds, variant=v, feddtl=fm.loc['feddtl'].mean(), other=fm.loc[v].mean(), diff=dd.mean(),
                             feddtl_higher=int((dd > 0).sum()), p=wilcoxon(dd, zero_method='zsplit').pvalue))
        r = pd.DataFrame(rows); r['p_holm'] = holm(r.p); out.append(r)
        fm.round(4).to_csv(T + f"v6_ablation_per_fold_{ds}.csv")
    A = pd.concat(out); A.round(4).to_csv(T + "v6_ablations.csv"); print(A.round(3).to_string()); return A


def rng_check():
    v6 = load(R6 + 'cic/runs/'); v6 = v6[(v6.exp == 'abl') & (v6.alpha == 0.5) & (v6.lam == 0.01)]
    e1 = load(W + "/.cache/results_cic/main/"); e1 = e1[(e1['round'] == 30) & (e1.seed <= 2)]
    rows = []
    for m in ['feddtl', 'local', 'fedprox', 'fedproto']:
        a = fold_means(v6[v6.method == m].assign(variant=m)).groupby('fam').mean().reindex(CIC_F6)
        b = fold_means(e1[e1.method == m].assign(variant=m)).groupby('fam').mean().reindex(CIC_F6)
        rows.append(dict(method=m, v6=a.mean(), e1=b.mean(), mean_abs_fold_diff=(a - b).abs().mean(), max_abs_fold_diff=(a - b).abs().max()))
    R = pd.DataFrame(rows); R.round(4).to_csv(T + "v6_rng_check.csv"); print(R.round(3)); return R


def alpha_sweep():
    d = load(R6 + 'cic/runs/'); d = d[(d.lam == 0.01) & d.method.isin(['feddtl', 'fedprox', 'local'])]
    d = d[(d.exp == 'alpha') | ((d.exp == 'abl') & (d.alpha == 0.5))]
    fm = prim(d).groupby(['method', 'alpha', 'fam', 'seed'])['zd_dr@1'].mean().groupby(['method', 'alpha', 'fam']).mean()
    S = fm.groupby(['method', 'alpha']).mean().unstack('alpha'); win = fm[fm.index.get_level_values('fam').isin(CIC_F6[2:])].groupby(['method', 'alpha']).mean().unstack('alpha')
    out = pd.concat({'six_folds': S, 'window_matched': win}, axis=1); out.round(4).to_csv(T + "v6_alpha_sweep.csv"); print(out.round(3)); return out


def window_test():
    e1 = load(W + "/.cache/results_cic/main/"); e1 = e1[(e1['round'] == 30) & (e1.seed <= 2)]
    res = {}
    for tag, sub in [('original (E1)', None), ('pseudo-100 windows', 'cic_agg10/runs/'), ('without Number', 'cic_nonumber/runs/')]:
        d = e1 if sub is None else load(R6 + sub)
        d = d[d.fam.isin(['volumetric', 'mirai']) & d.method.isin(['local', 'fedavg', 'fedprox', 'feddtl', 'rf_fused', 'central'])]
        res[tag] = prim(d).groupby(['method', 'fam', 'seed'])['zd_dr@1'].mean().groupby(['method', 'fam']).mean().unstack('fam')
    out = pd.concat(res, axis=1); out.round(4).to_csv(T + "v6_window_test.csv"); print(out.round(3).to_string())
    pv = {}
    for tag, sub in [('pseudo-100 windows', 'cic_agg10/runs/'), ('without Number', 'cic_nonumber/runs/')]:
        d = prim(load(R6 + sub)); pv[tag] = d.groupby(['method', 'fam', 'view'])['zd_dr@1'].mean().unstack(['fam', 'view'])
    P = pd.concat(pv, axis=1); P.round(4).to_csv(T + "v6_window_test_per_view.csv")
    mean6 = out.groupby(level=0, axis=1).mean() if False else {k: res[k].mean() for k in res}
    print("six-method means:", {k: v.round(3).to_dict() for k, v in mean6.items()}); return out


def e4():
    d = load(R6 + 'x/'); d = d[d.score == 'fused']
    fm = d.groupby(['cond', 'method', 'fam', 'testbed', 'seed'])['zd_dr@1'].mean().groupby(['cond', 'method', 'fam', 'testbed']).mean()
    both = fm.loc['both'].unstack('testbed')
    print("E4 'both' (held out everywhere):\n", both.groupby('method').mean().round(3))
    both.round(4).to_csv(T + "v6_e4_both.csv")
    rows = []
    for m in ['feddtl', 'fedproto']:
        g = []
        for fam in ['recon', 'web', 'bruteforce', 'spoofing']:
            g.append(('T', fam, fm.loc[('ton_only', m, fam, 'T')] - fm.loc[('both', m, fam, 'T')]))
            g.append(('C', fam, fm.loc[('cic_only', m, fam, 'C')] - fm.loc[('both', m, fam, 'C')]))
        dd = np.array([x[2] for x in g])
        perm = np.array([fm.loc[('perm_ton_only', m, fam, 'T')] - fm.loc[('both', m, fam, 'T')] for fam in ['recon', 'web', 'bruteforce', 'spoofing']])
        rows.append(dict(method=m, mean_gain=dd.mean(), positive=int((dd > 0).sum()), n=len(dd), p_signflip=signflip_p(dd),
                         ton_side=dd[0::2].mean(), cic_side=dd[1::2].mean(), perm_control_gain=perm.mean(),
                         **{f"{s}_{f}": v for s, f, v in g}))
    pos = []
    for m in ['fedavg', 'feddtl', 'fedproto']:
        for fam in ['recon', 'web', 'bruteforce', 'spoofing']:
            a = d[(d.cond == 'pos_t1') & (d.method == m) & (d.fam == fam) & (d.client == 'T1')].groupby('seed')['zd_dr@1'].mean().mean()
            b = d[(d.cond == 'both') & (d.method == m) & (d.fam == fam) & (d.client == 'T1')].groupby('seed')['zd_dr@1'].mean().mean()
            pos.append(dict(method=m, fam=fam, T1_pos=a, T1_both=b, gain=a - b))
    G = pd.DataFrame(rows); Pc = pd.DataFrame(pos)
    G.round(4).to_csv(T + "v6_e4_transfer_gain.csv"); Pc.round(4).to_csv(T + "v6_e4_positive_control.csv")
    print(G.round(3).T.to_string()); print(Pc.round(3).to_string()); print(Pc.groupby('method').gain.mean().round(3))
    return G, Pc


if __name__ == '__main__':
    for f in (ablations, rng_check, alpha_sweep, window_test, e4):
        try: f()
        except Exception as e: print(f.__name__, "failed:", repr(e))


def review_additions():
    """Runs added after internal review (outside plan_v6.md): E4 FedDTL without prototypes, FedProto
    positive control, and the window-test negative control (re-aggregated data, recon and spoofing held out)."""
    d = load(R6 + 'x/'); d = d[d.score == 'fused']
    fm = d.groupby(['cond', 'method', 'fam', 'testbed', 'seed'])['zd_dr@1'].mean().groupby(['cond', 'method', 'fam', 'testbed']).mean()
    F = ['recon', 'web', 'bruteforce', 'spoofing']
    dd = np.array([fm[('ton_only', 'feddtl_noproto', f, 'T')] - fm[('both', 'feddtl_noproto', f, 'T')] for f in F] +
                  [fm[('cic_only', 'feddtl_noproto', f, 'C')] - fm[('both', 'feddtl_noproto', f, 'C')] for f in F])
    print("feddtl_noproto cross-testbed gain", dd.mean().round(4), "positive", (dd > 0).sum(), "p", signflip_p(dd))
    m = d[d.cond == 'both'].groupby(['method', 'testbed', 'fam', 'seed'])[['zd_dr@1', 'zd_pauc1', 'zd_tpr_oracle1', 'fpr_test']].mean().groupby(['method', 'testbed']).mean()
    m.round(4).to_csv(T + "v6_e4_both_metrics.csv")
    e1 = load(W + "/.cache/results_cic/main/"); e1 = e1[(e1['round'] == 30) & (e1.seed <= 2)]
    ag = load(R6 + 'cic_agg10/runs/'); M = ['local', 'fedavg', 'fedprox', 'feddtl', 'rf_fused', 'central']; res = {}
    for tag, x in [('original (E1)', e1), ('pseudo-100 windows', ag)]:
        x = prim(x[x.fam.isin(['recon', 'spoofing']) & x.method.isin(M)])
        res[tag] = x.groupby(['method', 'fam', 'seed'])['zd_dr@1'].mean().groupby(['method', 'fam']).mean().unstack('fam')
    out = pd.concat(res, axis=1); out.round(4).to_csv(T + "v6_window_negative_control.csv"); print(out.round(3))
