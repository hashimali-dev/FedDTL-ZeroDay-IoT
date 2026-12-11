"""Statistics and tables for the CICIoT2023 replication (same procedures as the TON_IoT v4 analysis).
Primary comparators (pre-specified): fedprox, fedavg_union, rf_fused, local; Holm over these four.
TOST margin +-0.05 pre-specified for FedDTL vs local and vs fedavg. Added after the plan (exploratory):
the window-matched four-fold set, the pooled Wilcoxon over 12 folds here, and the dataset-stratified
sign-flip permutation test reported in the paper (pooled_stratified_perm.csv, computed in a separate cell)."""
import json, glob, os, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, t as tdist
import statsmodels.formula.api as smf

W = os.environ.get("CS_WORKDIR", ".")
RC = W + "/.cache/results_cic/"; RI = W + "/.cache/results_cic_iat_aligned/"; T = W + "/results/tables/"
PRIM = {'rf': 'clf', 'iforest': 'rec', 'fedae': 'rec'}
MET = ['zd_dr@1', 'zd_pauc1', 'zd_auroc', 'zd_auprc', 'zd_tpr_oracle1', 'zd_dr@0.1', 'known_dr@1', 'known_f1', 'fpr_test', 'val_known_auroc']
F6 = ['volumetric', 'mirai', 'recon', 'spoofing', 'web', 'bruteforce']
WIN10 = ['recon', 'spoofing', 'web', 'bruteforce']
ORDER = ['feddtl', 'local', 'fedavg', 'fedprox', 'fedavg_union', 'fedproto', 'fedae', 'central', 'rf_fused', 'rf', 'iforest']
PRIMARY_COMP = ['fedprox', 'fedavg_union', 'rf_fused', 'local']
R_SEL = 30
rng = np.random.default_rng(0)


def load(d, sub):
    rows = []
    for f in glob.glob(d + sub + "/*.json"): rows += json.load(open(f))
    return pd.DataFrame(rows)


def prim(df, rnd=R_SEL):
    d = df[df['round'] == rnd]; return d[[PRIM.get(m, 'fused') == s for m, s in zip(d.method, d.score)]]


def seed_level(df, rnd=R_SEL): return prim(df, rnd).groupby(['method', 'fam', 'seed'])[MET].mean()
def fold_level(df, rnd=R_SEL): return seed_level(df, rnd).groupby(['method', 'fam']).mean()


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for r, i in enumerate(o): run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj


def mm_t(sl, a, b, fams, metric='zd_dr@1'):
    s = (sl.loc[a][metric] - sl.loc[b][metric]).reset_index(); s = s[s.fam.isin(fams)].rename(columns={metric: 'd'})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); f = smf.mixedlm("d ~ 1", s, groups=s["fam"]).fit(reml=True)
    est, se, df_ = f.params['Intercept'], f.bse['Intercept'], len(fams) - 1
    return est, est - tdist.ppf(.975, df_) * se, est + tdist.ppf(.975, df_) * se, 2 * (1 - tdist.cdf(abs(est / se), df_))


def compare(fl, sl, a, b, metric, fams, margin=None):
    d = (fl.loc[a][metric].reindex(fams) - fl.loc[b][metric].reindex(fams)).values
    p = wilcoxon(d, zero_method='zsplit').pvalue if np.any(d != 0) else 1.0
    boot = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    out = dict(A=a, B=b, metric=metric, mean_diff=d.mean(), ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5),
               wins=int((d > 0).sum()), n_folds=len(d), p=p)
    e, lo, hi, pt = mm_t(sl, a, b, fams, metric); out.update(mm_est=e, mm_lo=lo, mm_hi=hi, mm_p_t=pt)
    if margin is not None:
        se = d.std(ddof=1) / np.sqrt(len(d)); tq = tdist.ppf(0.95, len(d) - 1); lo, hi = d.mean() - tq * se, d.mean() + tq * se
        out.update(tost_margin=margin, ci90_lo=lo, ci90_hi=hi, equivalent=bool(lo > -margin and hi < margin))
    return out


def stats_block(fl, sl, fams, comps, tag, margins=('local', 'fedavg')):
    rows = []
    for metric in ['zd_dr@1', 'zd_pauc1']:
        rr = [compare(fl, sl, 'feddtl', b, metric, fams, 0.05 if (b in margins and metric == 'zd_dr@1') else None) for b in comps]
        for r, a, am in zip(rr, holm([r['p'] for r in rr]), holm([r['mm_p_t'] for r in rr])): r['p_holm'] = a; r['mm_p_t_holm'] = am; r['set'] = tag; rows.append(r)
    return rows


def main():
    m = load(RC, 'main'); sl = seed_level(m); fl = fold_level(m)
    print("runs per method:", m[m['round'] == R_SEL].groupby('method').size().to_dict())
    Tb = fl.loc[(slice(None), F6), :].groupby('method').mean().reindex(ORDER)
    ss = sl.loc[(slice(None), F6, slice(None)), :].groupby(['method', 'seed']).mean().groupby('method').std().reindex(ORDER)
    Tb['zd_dr@1_sdseed'] = ss['zd_dr@1']
    Tw = fl.loc[(slice(None), WIN10), :].groupby('method').mean().reindex(ORDER)
    Tb.round(4).to_csv(T + "cic_table_main.csv"); Tw.round(4).to_csv(T + "cic_table_main_win10.csv")
    fl['zd_dr@1'].unstack().reindex(ORDER)[F6].round(4).to_csv(T + "cic_zd_dr_per_fold.csv")
    fl['zd_pauc1'].unstack().reindex(ORDER)[F6].round(4).to_csv(T + "cic_pauc_per_fold.csv")
    print(Tb[['zd_dr@1', 'zd_dr@1_sdseed', 'zd_pauc1', 'zd_auroc', 'zd_tpr_oracle1', 'known_f1', 'fpr_test']].round(3).to_string())
    print("window-10 folds only:\n", Tw[['zd_dr@1', 'zd_pauc1', 'zd_tpr_oracle1', 'fpr_test']].round(3).to_string())
    print(fl['zd_dr@1'].unstack().reindex(ORDER)[F6].round(3).to_string())
    others = [b for b in ORDER if b not in ['feddtl'] + PRIMARY_COMP]
    rows = stats_block(fl, sl, F6, PRIMARY_COMP, 'primary6') + stats_block(fl, sl, F6, others, 'secondary6') \
        + stats_block(fl, sl, WIN10, PRIMARY_COMP, 'primary_win10')
    st = pd.DataFrame(rows); st.round(4).to_csv(T + "cic_stats.csv")
    print(st[st.metric == 'zd_dr@1'][['set', 'B', 'mean_diff', 'ci_lo', 'ci_hi', 'wins', 'n_folds', 'p', 'p_holm', 'mm_est', 'mm_p_t_holm', 'ci90_lo', 'ci90_hi', 'equivalent']].round(3).to_string())
    # vs local for full-model methods
    vl = []
    for a in ['fedprox', 'fedavg_union', 'rf_fused', 'fedavg', 'fedae']:
        r = compare(fl, sl, a, 'local', 'zd_dr@1', F6); vl.append(r)
    vl = pd.DataFrame(vl); vl['p_holm'] = holm(vl.p); vl['mm_p_t_holm'] = holm(vl.mm_p_t); vl.round(4).to_csv(T + "cic_vs_local.csv")
    print(vl[['A', 'mean_diff', 'wins', 'p_holm', 'mm_p_t_holm']].round(3))
    # budget 20 vs 30 (same runs)
    f20 = fold_level(m, 20)
    print("round 20 vs 30 fused zd_dr@1:", {mm: (round(f20.loc[mm]['zd_dr@1'].reindex(F6).mean(), 3), round(fl.loc[mm]['zd_dr@1'].reindex(F6).mean(), 3))
                                           for mm in ['feddtl', 'local', 'fedavg', 'fedprox', 'fedavg_union', 'fedproto', 'central']})
    # score decomposition
    NN = ['feddtl', 'local', 'fedavg', 'fedprox', 'fedavg_union', 'fedproto', 'central']
    d = m[(m['round'] == R_SEL) & m.method.isin(NN)]
    dec = d.groupby(['method', 'score', 'fam', 'seed'])[['zd_dr@1', 'zd_auroc', 'fpr_test']].mean().groupby(['method', 'score', 'fam']).mean()
    dec.round(4).to_csv(T + "cic_score_decomposition.csv")
    print(dec['zd_dr@1'].unstack().round(3).to_string())
    # communication
    print("comm per round:", m[m['round'] == R_SEL].groupby('method').comm_floats_per_round.max().to_dict())
    # transfer (E3)
    t = load(RC, 'transfer')
    if len(t):
        tA = t[t.zd_for_client & (t.view == 'A')]; slT = seed_level(tA); flT = fold_level(tA)
        TM = ['feddtl', 'feddtl_intra', 'fedproto', 'local', 'fedavg', 'fedavg_union']
        TT = flT.loc[(slice(None), F6), :].groupby('method').mean().reindex(TM); TT.round(4).to_csv(T + "cic_table_transfer.csv")
        print(TT[['zd_dr@1', 'zd_pauc1', 'zd_auroc', 'known_f1', 'fpr_test']].round(3))
        rr = [compare(flT, slT, 'feddtl', b, 'zd_dr@1', F6) for b in TM[1:]]
        tr = pd.DataFrame(rr); tr['p_holm'] = holm(tr.p); tr['mm_p_t_holm'] = holm(tr.mm_p_t); tr.round(4).to_csv(T + "cic_transfer_stats.csv")
        print(tr[['B', 'mean_diff', 'wins', 'p_holm', 'mm_est', 'mm_p_t_holm']].round(3))
        mA = m[(m.view == 'A') & (m.seed <= 2)]; flA = fold_level(mA); g = []
        for meth in ['feddtl', 'fedproto', 'fedavg_union', 'local', 'fedavg']:
            dd = (flT.loc[meth]['zd_dr@1'] - flA.loc[meth]['zd_dr@1']).reindex(F6).values
            g.append(dict(method=meth, E1=flA.loc[meth]['zd_dr@1'].reindex(F6).mean(), E3=flT.loc[meth]['zd_dr@1'].reindex(F6).mean(), gain=dd.mean(), wins=int((dd > 0).sum())))
        G = pd.DataFrame(g); G.round(4).to_csv(T + "cic_transfer_gain.csv"); print(G.round(3))
    # sensitivity: 7-category split (ddos, dos held out separately)
    s7 = load(RC, 'sens7')
    if len(s7):
        f7 = fold_level(s7); S7 = f7['zd_dr@1'].unstack().round(4); S7.to_csv(T + "cic_sens7.csv"); print("sens7:\n", S7)
    # sensitivity: IAT kept
    mi = load(RI, 'main')
    if len(mi):
        fi = fold_level(mi); SI = fi['zd_dr@1'].unstack()[F6]; SI['mean'] = SI.mean(1)
        base = fold_level(m[m.seed.isin(mi.seed.unique())])['zd_dr@1'].unstack()[F6]; base = base.loc[SI.index]; base['mean'] = base.mean(1)
        out = pd.concat({'with_iat': SI, 'without_iat_same_seeds': base}, axis=1).round(4); out.to_csv(T + "cic_sens_iat.csv")
        print("IAT:\n", out[[('with_iat', 'mean'), ('without_iat_same_seeds', 'mean')]])
    # pooled 12 folds with TON_IoT (secondary)
    ton = pd.read_csv(T + "v4_zd_dr_per_fold.csv", index_col=0).drop(columns=['ransomware'])
    cic = fl['zd_dr@1'].unstack()[F6]
    pool = []
    for b in PRIMARY_COMP + ['fedavg', 'fedproto']:
        dd = np.r_[(ton.loc['feddtl'] - ton.loc[b]).values, (cic.loc['feddtl'] - cic.loc[b]).values]
        pool.append(dict(B=b, n_folds=len(dd), mean_diff=dd.mean(), wins=int((dd > 0).sum()), p=wilcoxon(dd, zero_method='zsplit').pvalue))
    P = pd.DataFrame(pool); P['p_holm_primary'] = np.nan
    ip = P.B.isin(PRIMARY_COMP); P.loc[ip, 'p_holm_primary'] = holm(P.loc[ip, 'p'])
    P.round(4).to_csv(T + "pooled12_stats.csv"); print("pooled 12 folds:\n", P.round(4))


if __name__ == '__main__':
    main()
