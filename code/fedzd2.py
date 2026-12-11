"""Revision experiments for the FedDTL paper (v4).
Adds: training-budget checkpoints, learning-rate and lambda sensitivity, FedProto-style and
fused random-forest baselines, partial AUROC up to 1% FPR (McClish), an oracle-threshold
diagnostic, and per-record fused test scores. Reuses data preparation and models of fedzd.py.

Pre-specified selection rule (written before any v4 run):
  the configuration is chosen on VALIDATION data only (benign + known attacks of each client,
  the held-out family is absent from validation). Criterion = mean over clients, tuning folds and
  tuned methods of the validation AUROC of known attacks vs benign (fused score).
  lr: the value with the higher criterion at its best checkpoint. lambda: same, FedDTL only.
  rounds: the smallest checkpoint whose criterion is within 0.005 of the best checkpoint.
"""
import copy, os, json, time
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import RandomForestClassifier, IsolationForest
import fedzd
from fedzd import (prepare, partition, Net, METHODS, sets_for, grp_params, class_weights, nn_scores,
                   robust_z, add_fused, view_cols, CLIENTS, VIEWS, FAMILIES, CI, K, safe_sd, ZCLIP, C)

torch.set_num_threads(1)
RES = C + "results_v4/"
METHODS2 = dict(METHODS)
# FedProto-style: every parameter private; only class prototypes are exchanged (Tan et al., AAAI 2022)
METHODS2['fedproto'] = dict(scope=None, groups=[], mu=0, proto='all', ae_only=False, inp='view')


def train_fl(method, cl, seed, rounds, lr, lam, ckpts, bs=256):
    cfg = METHODS2[method]
    torch.manual_seed(seed)
    nets = [Net(c['Xt'].shape[1]) for c in cl]
    shared_sets = sets_for(cfg['scope'])
    for S in shared_sets:
        for g in cfg['groups']:
            for i in S[1:]:
                for p, q in zip(grp_params(nets[i], g), grp_params(nets[S[0]], g)): p.data.copy_(q.data)
    opts = [torch.optim.Adam(n.parameters(), lr=lr) for n in nets]
    proto_sets = sets_for(cfg['proto']) if cfg['proto'] else None
    P = [None] * len(cl)
    gen = np.random.default_rng(seed)
    snaps = {}
    for r in range(1, rounds + 1):
        ref = [[p.detach().clone() for p in n.parameters()] for n in nets] if cfg['mu'] > 0 else None
        for i, (n, o, c) in enumerate(zip(nets, opts, cl)):
            X, y, cw = c['Xt'], c['yt'], c['cw']
            perm = torch.from_numpy(gen.permutation(len(y)))
            for s in range(0, len(y), bs):
                b = perm[s:s + bs]; xb, yb = X[b], y[b]
                z, lg, rc = n(xb)
                loss = torch.zeros(())
                if not cfg['ae_only']:
                    loss = loss + F.cross_entropy(lg, yb, weight=cw)
                nm = yb == 0
                if nm.any(): loss = loss + F.mse_loss(rc[nm], xb[nm])
                if P[i] is not None and lam > 0:
                    Pm, avail = P[i]; a = avail[yb]
                    if a.any(): loss = loss + lam * ((z[a] - Pm[yb[a]]) ** 2).sum(1).mean()
                if ref is not None:
                    loss = loss + cfg['mu'] / 2 * sum(((p - q) ** 2).sum() for p, q in zip(n.parameters(), ref[i]))
                if not loss.requires_grad: continue
                o.zero_grad(); loss.backward(); o.step()
        for S in shared_sets:
            if len(S) < 2 or not cfg['groups']: continue
            w = np.array([len(cl[i]['yt']) for i in S], float); w /= w.sum()
            for g in cfg['groups']:
                plist = [grp_params(nets[i], g) for i in S]
                for j in range(len(plist[0])):
                    avg = sum(wk * plist[k][j].data for k, wk in enumerate(w))
                    for k in range(len(S)): plist[k][j].data.copy_(avg)
        if proto_sets:
            with torch.no_grad():
                loc = []
                for n, c in zip(nets, cl):
                    z = n.enc(c['Xt']); s_ = torch.zeros(K, z.shape[1]); cnt = torch.zeros(K)
                    s_.index_add_(0, c['yt'], z); cnt.index_add_(0, c['yt'], torch.ones(len(c['yt'])))
                    loc.append((s_, cnt))
                for S in proto_sets:
                    s_ = sum(loc[i][0] for i in S); cnt = sum(loc[i][1] for i in S)
                    Pm = s_ / cnt.clamp(min=1).unsqueeze(1); avail = cnt > 0
                    for i in S: P[i] = (Pm, avail)
        if r in ckpts:
            snaps[r] = [copy.deepcopy(n) for n in nets]
    nshared = sum(sum(p.numel() for p in grp_params(nets[0], g)) for g in cfg['groups']) if cfg['scope'] else 0
    comm = 2 * (nshared + (K * 64 + K if proto_sets else 0))
    return snaps, comm


def train_central(Xtr, ytr, seed, epochs, lr, ckpts, ae_only=False, bs=256):
    torch.manual_seed(seed); n = Net(Xtr.shape[1]); o = torch.optim.Adam(n.parameters(), lr=lr)
    X = torch.from_numpy(Xtr); y = torch.from_numpy(ytr).long(); cw = class_weights(ytr)
    gen = np.random.default_rng(seed); snaps = {}
    for e in range(1, epochs + 1):
        perm = torch.from_numpy(gen.permutation(len(y)))
        for s in range(0, len(y), bs):
            b = perm[s:s + bs]; z, lg, rc = n(X[b]); loss = torch.zeros(())
            if not ae_only: loss = loss + F.cross_entropy(lg, y[b], weight=cw)
            nm = y[b] == 0
            if nm.any(): loss = loss + F.mse_loss(rc[nm], X[b][nm])
            if not loss.requires_grad: continue
            o.zero_grad(); loss.backward(); o.step()
        if e in ckpts: snaps[e] = copy.deepcopy(n)
    return snaps


def metrics(s_val, yv, s_test, y_test, fam_idx, excluded_idx):
    nv = yv == 0
    thr1 = np.quantile(s_val[nv], 0.99); thr01 = np.quantile(s_val[nv], 0.999)
    nm = y_test == 0; fm = np.isin(y_test, fam_idx); km = (~nm) & (~np.isin(y_test, excluded_idx))
    yb = np.r_[np.zeros(nm.sum()), np.ones(fm.sum())]; sb = np.r_[s_test[nm], s_test[fm]]
    thr_o = np.quantile(s_test[nm], 0.99)     # oracle: 1% FPR on TEST benign (diagnostic only)
    out = {'zd_dr@1': float((s_test[fm] > thr1).mean()), 'zd_dr@0.1': float((s_test[fm] > thr01).mean()),
           'fpr_test': float((s_test[nm] > thr1).mean()), 'n_zd': int(fm.sum()),
           'zd_auroc': float(roc_auc_score(yb, sb)), 'zd_auprc': float(average_precision_score(yb, sb)),
           'zd_pauc1': float(roc_auc_score(yb, sb, max_fpr=0.01)),
           'zd_tpr_oracle1': float((s_test[fm] > thr_o).mean()),
           'known_dr@1': float((s_test[km] > thr1).mean())}
    tp = (s_test[km] > thr1).sum(); fp = (s_test[nm] > thr1).sum(); fn = km.sum() - tp
    out['known_f1'] = float(2 * tp / (2 * tp + fp + fn))
    kv = (~nv) & (~np.isin(yv, excluded_idx))     # validation criterion: known attacks vs benign
    out['val_known_auroc'] = float(roc_auc_score(np.r_[np.zeros(nv.sum()), np.ones(kv.sum())],
                                                 np.r_[s_val[nv], s_val[kv]])) if kv.sum() > 0 else np.nan
    return out


def run_cell(exp, fam, seed, alpha, methods, rounds, lr, lam, ckpts=None, save_scores=False, D=None):
    D = D or prepare()
    ckpts = sorted(set(ckpts or [rounds]))
    (Xtr, ytr), (Xva, yva), (Xte, yte) = D['data']['train'], D['data']['val'], D['data']['test']
    groups = D['groups']; full = np.arange(Xtr.shape[1])
    fam_idx = [CI[c] for c in FAMILIES[fam]]
    tr_parts, va_parts = partition(ytr, yva, seed, alpha)
    excl = {k: (fam_idx if (exp != 'transfer' or t == 'A') else []) for k, (_, t) in enumerate(CLIENTS)}
    cl = []
    for k, (cid, t) in enumerate(CLIENTS):
        cols = view_cols(groups, t)
        it = tr_parts[k][~np.isin(ytr[tr_parts[k]], excl[k])]
        iv = va_parts[k][~np.isin(yva[va_parts[k]], excl[k])]
        mu = Xtr[it][:, cols].mean(0); sd = safe_sd(Xtr[it][:, cols])
        def tf(X, cols=cols, mu=mu, sd=sd, union=False):
            Z = np.clip((X[:, cols] - mu) / sd, -ZCLIP, ZCLIP).astype(np.float32)
            if not union: return Z
            U = np.zeros((len(X), len(full)), np.float32); U[:, cols] = Z; return U
        cl.append(dict(cid=cid, t=t, cols=cols, it=it, iv=iv, tf=tf, excl=excl[k]))
    rows, saved = [], {}

    def record(method, k, sv, yv, st, r, comm=0):
        c = cl[k]
        for sk in [s for s in st]:
            m = metrics(sv[sk], yv, st[sk], yte, fam_idx, c['excl'])
            rows.append(dict(exp=exp, fam=fam, seed=seed, alpha=alpha, method=method, client=c['cid'], view=c['t'],
                             zd_for_client=bool(len(c['excl'])), score=sk, round=r, lr=lr, lam=lam,
                             comm_floats_per_round=comm, **m))
        if save_scores and r == rounds:
            key = 'fused' if 'fused' in st else list(st)[0]
            saved[f"{method}|{c['cid']}"] = st[key].astype(np.float16)

    def fuse(sv, st):
        nv = sv['_n']
        zv = [robust_z(sv[k], sv[k][nv]) for k in ('clf', 'rec')]; zt = [robust_z(st[k], sv[k][nv]) for k in ('clf', 'rec')]
        sv['fused'] = (zv[0] + zv[1]) / 2; st['fused'] = (zt[0] + zt[1]) / 2

    for method in methods:
        t0 = time.time()
        if method in METHODS2:
            union = METHODS2[method]['inp'] == 'union'
            for c in cl:
                c['Xt'] = torch.from_numpy(c['tf'](Xtr[c['it']], union=union)); c['yt'] = torch.from_numpy(ytr[c['it']]).long()
                c['cw'] = class_weights(ytr[c['it']])
            snaps, comm = train_fl(method, cl, seed, rounds, lr, lam, ckpts)
            for r, nets in snaps.items():
                for k, c in enumerate(cl):
                    yv = yva[c['iv']]
                    sv = nn_scores(nets[k], c['tf'](Xva[c['iv']], union=union)); sv['_n'] = yv == 0
                    st = nn_scores(nets[k], c['tf'](Xte, union=union))
                    if METHODS2[method]['ae_only']:
                        sv = {'rec': sv['rec']}; st = {'rec': st['rec']}
                    else:
                        fuse(sv, st); sv.pop('_n')
                    record(method, k, sv, yv, st, r, comm)
        else:
            for v in VIEWS:
                ks = [k for k, (_, t) in enumerate(CLIENTS) if t == v]
                cols = view_cols(groups, v)
                it = np.concatenate([cl[k]['it'] for k in ks]); mu = Xtr[it][:, cols].mean(0); sd = safe_sd(Xtr[it][:, cols])
                tf = lambda X: np.clip((X[:, cols] - mu) / sd, -ZCLIP, ZCLIP).astype(np.float32)
                if method == 'central':
                    snaps = train_central(tf(Xtr[it]), ytr[it], seed, rounds, lr, ckpts)
                elif method in ('rf', 'rf_fused'):
                    rf = RandomForestClassifier(n_estimators=50, max_samples=0.5, min_samples_leaf=2, n_jobs=1, random_state=seed)
                    rf.fit(tf(Xtr[it]), (ytr[it] != 0).astype(int))
                    if method == 'rf_fused':   # benign-only autoencoder on the same pooled view, same budget
                        ae = train_central(tf(Xtr[it][ytr[it] == 0]), ytr[it][ytr[it] == 0], seed, rounds, lr, [rounds], ae_only=True)[rounds]
                elif method == 'iforest':
                    iso = IsolationForest(n_estimators=100, random_state=seed).fit(tf(Xtr[it][ytr[it] == 0]))
                for k in ks:
                    Xv = tf(Xva[cl[k]['iv']]); Xt = tf(Xte); yv = yva[cl[k]['iv']]
                    if method == 'central':
                        for r, net in snaps.items():
                            sv = nn_scores(net, Xv); st = nn_scores(net, Xt); sv['_n'] = yv == 0; fuse(sv, st); sv.pop('_n')
                            record(method, k, sv, yv, st, r)
                        continue
                    if method == 'rf':
                        sv = {'clf': rf.predict_proba(Xv)[:, 1]}; st = {'clf': rf.predict_proba(Xt)[:, 1]}
                    elif method == 'rf_fused':
                        sv = {'clf': rf.predict_proba(Xv)[:, 1], 'rec': nn_scores(ae, Xv)['rec'], '_n': yv == 0}
                        st = {'clf': rf.predict_proba(Xt)[:, 1], 'rec': nn_scores(ae, Xt)['rec']}
                        fuse(sv, st); sv.pop('_n')
                    else:
                        sv = {'rec': -iso.score_samples(Xv)}; st = {'rec': -iso.score_samples(Xt)}
                    record(method, k, sv, yv, st, rounds)
        for r_ in rows:
            if r_['method'] == method and 'sec' not in r_: r_['sec'] = round(time.time() - t0, 1)
    return rows, saved


def run_jobs(jobs, tag, sub):
    os.makedirs(RES + sub, exist_ok=True); D = prepare()
    for j in jobs:
        exp, fam, seed, alpha, methods, rounds, lr, lam, ckpts, save = j
        name = f"{exp}_{fam}_s{seed}_a{alpha}_r{rounds}_lr{lr}_lam{lam}_{'-'.join(methods)}"
        f = RES + sub + "/" + name + ".json"
        if os.path.exists(f): continue
        rows, saved = run_cell(exp, fam, seed, alpha, methods, rounds, lr, lam, ckpts, save, D)
        if save: np.savez_compressed(f.replace('.json', '_scores.npz'), **saved)
        json.dump(rows, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
        print(tag, "done", name, flush=True)
