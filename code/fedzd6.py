"""Revision v6 (post hoc to the main results; analysis plan fixed in plan_v6.md before these runs).

* train_fl6: same training as fedzd2.train_fl, but every client has its own batch-order stream
  (np.random.default_rng([seed, client])) and its own initialisation (torch seed 1000*seed + client),
  so a client's training does not depend on how many records other clients hold.
* new method 'feddtl_bbonly': FedDTL sharing the backbone only (head private), prototypes shared.
* E4 cross-testbed federation: three TON_IoT clients (75 features) and three CICIoT2023 clients
  (38 features) with a shared family-level label space.
"""
import os, sys, json, time, copy
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fedzd, fedzd2
from fedzd import Net, grp_params, safe_sd, ZCLIP, nn_scores, robust_z
from fedzd2 import metrics

C = fedzd.C
fedzd2.METHODS2['feddtl_bbonly'] = dict(scope='all', groups=['bb'], mu=0, proto='all', ae_only=False, inp='view')
METHODS6 = fedzd2.METHODS2


def sets6(scope, types):
    if scope is None: return [[i] for i in range(len(types))]
    if scope == 'all': return [list(range(len(types)))]
    return [[i for i, t in enumerate(types) if t == ty] for ty in sorted(set(types))]


def train_fl6(method, cl, seed, rounds, lr, lam, ckpts, K, bs=256):
    cfg = METHODS6[method]; types = [c['t'] for c in cl]
    nets = []
    for i, c in enumerate(cl):
        torch.manual_seed(1000 * seed + i); nets.append(Net(c['Xt'].shape[1], k=K))
    shared = sets6(cfg['scope'], types)
    for S in shared:
        for g in cfg['groups']:
            for i in S[1:]:
                for p, q in zip(grp_params(nets[i], g), grp_params(nets[S[0]], g)): p.data.copy_(q.data)
    opts = [torch.optim.Adam(n.parameters(), lr=lr) for n in nets]
    psets = sets6(cfg['proto'], types) if cfg['proto'] else None
    P = [None] * len(cl); gens = [np.random.default_rng([seed, i]) for i in range(len(cl))]; snaps = {}
    for r in range(1, rounds + 1):
        ref = [[p.detach().clone() for p in n.parameters()] for n in nets] if cfg['mu'] > 0 else None
        for i, (n, o, c) in enumerate(zip(nets, opts, cl)):
            X, y, cw = c['Xt'], c['yt'], c['cw']
            perm = torch.from_numpy(gens[i].permutation(len(y)))
            for s in range(0, len(y), bs):
                b = perm[s:s + bs]; xb, yb = X[b], y[b]
                z, lg, rc = n(xb); loss = torch.zeros(())
                if not cfg['ae_only']: loss = loss + F.cross_entropy(lg, yb, weight=cw)
                nm = yb == 0
                if nm.any(): loss = loss + F.mse_loss(rc[nm], xb[nm])
                if P[i] is not None and lam > 0:
                    Pm, avail = P[i]; a = avail[yb]
                    if a.any(): loss = loss + lam * ((z[a] - Pm[yb[a]]) ** 2).sum(1).mean()
                if ref is not None:
                    loss = loss + cfg['mu'] / 2 * sum(((p - q) ** 2).sum() for p, q in zip(n.parameters(), ref[i]))
                if not loss.requires_grad: continue
                o.zero_grad(); loss.backward(); o.step()
        for S in shared:
            if len(S) < 2 or not cfg['groups']: continue
            w = np.array([len(cl[i]['yt']) for i in S], float); w /= w.sum()
            for g in cfg['groups']:
                pl = [grp_params(nets[i], g) for i in S]
                for j in range(len(pl[0])):
                    avg = sum(wk * pl[k][j].data for k, wk in enumerate(w))
                    for k in range(len(S)): pl[k][j].data.copy_(avg)
        if psets:
            with torch.no_grad():
                loc = []
                for n, c in zip(nets, cl):
                    z = n.enc(c['Xt']); s_ = torch.zeros(K, z.shape[1]); cnt = torch.zeros(K)
                    s_.index_add_(0, c['yt'], z); cnt.index_add_(0, c['yt'], torch.ones(len(c['yt'])))
                    loc.append((s_, cnt))
                for S in psets:
                    s_ = sum(loc[i][0] for i in S); cnt = sum(loc[i][1] for i in S)
                    Pm = s_ / cnt.clamp(min=1).unsqueeze(1); avail = cnt > 0
                    for i in S: P[i] = (Pm, avail)
        if r in ckpts: snaps[r] = [copy.deepcopy(n) for n in nets]
    return snaps, 0


def install_single():
    """Make fedzd2.run_cell use train_fl6 (for ablations, alpha sweep and window tests)."""
    def tf(method, cl, seed, rounds, lr, lam, ckpts, bs=256):
        for c, (_, t) in zip(cl, fedzd.CLIENTS): c['t'] = t
        return train_fl6(method, cl, seed, rounds, lr, lam, ckpts, fedzd2.K, bs)
    fedzd2.train_fl = tf


def class_weights_k(y, K):
    cnt = np.bincount(y, minlength=K).astype(float)
    w = np.where(cnt > 0, np.sqrt(cnt.sum() / (K * np.maximum(cnt, 1))), 0.)
    return torch.tensor(w, dtype=torch.float32)


# ----------------------------------------------------------------------------- E4 cross-testbed federation
XCLASSES = ['benign', 'recon', 'web', 'bruteforce', 'spoofing']
XK = len(XCLASSES)
TON_MAP = {'normal': 'benign', 'scanning': 'recon', 'injection': 'web', 'xss': 'web', 'password': 'bruteforce', 'mitm': 'spoofing'}
CIC_MAP = {'normal': 'benign', 'recon': 'recon', 'web': 'web', 'bruteforce': 'bruteforce', 'spoofing': 'spoofing'}
XFOLDS = ['recon', 'web', 'bruteforce', 'spoofing']
XCLIENTS = [('T1', 'T'), ('T2', 'T'), ('T3', 'T'), ('C1', 'C'), ('C2', 'C'), ('C3', 'C')]


def load_x():
    import pickle
    ton = fedzd.prepare()   # TON v3 pickle, all 75 features
    cic = pickle.load(open(C + "proc/cic_v1.pkl", "rb"))
    out = {}
    for name, D, classes, mp in [('T', ton, fedzd.CLASSES, TON_MAP), ('C', cic, ['normal', 'ddos', 'dos', 'mirai', 'recon', 'spoofing', 'web', 'bruteforce'], CIC_MAP)]:
        sp = {}
        for s in ['train', 'val', 'test']:
            X, y = D['data'][s]; lab = np.array([XCLASSES.index(mp[classes[v]]) if classes[v] in mp else -1 for v in y])
            keep = lab >= 0; sp[s] = (X[keep], lab[keep])
        out[name] = sp
    return out


def part3(y, seed, alpha, salt):
    rng = np.random.default_rng([1000 + seed, salt]); parts = [[], [], []]
    for c in range(XK):
        p = rng.dirichlet(alpha * np.ones(3))
        if c == 0: p = 0.5 * p + 0.5 / 3
        ic = np.where(y == c)[0]; rng.shuffle(ic)
        for k, pt in enumerate(np.split(ic, (np.cumsum(p)[:-1] * len(ic)).astype(int))): parts[k].append(pt)
    return [np.concatenate(p) for p in parts]


def run_x(cond, fam, seed, methods, rounds=50, lr=3e-3, lam=0.01, alpha=0.5, D=None):
    """cond: both | ton_only | cic_only | perm_ton_only | pos_t1"""
    D = D or load_x(); f = XCLASSES.index(fam); rows = []
    perm = None
    if cond == 'perm_ton_only':   # CIC attack labels permuted among attack classes (derangement), seed-specific
        rng = np.random.default_rng([7, seed]); ats = np.arange(1, XK)
        while True:
            pm = rng.permutation(ats)
            if np.all(pm != ats): break
        perm = np.r_[0, pm]
    cl = []
    for ds in ['T', 'C']:
        (Xtr, ytr), (Xva, yva), (Xte, yte) = D[ds]['train'], D[ds]['val'], D[ds]['test']
        ptr = part3(ytr, seed, alpha, 1 if ds == 'T' else 2); pva = part3(yva, seed, alpha, 3 if ds == 'T' else 4)
        for k in range(3):
            cid = f"{ds}{k + 1}"
            held = (cond == 'both' or (cond in ('ton_only', 'perm_ton_only') and ds == 'T') or (cond == 'cic_only' and ds == 'C')
                    or (cond == 'pos_t1' and (cid == 'T1' or ds == 'C')))
            excl = [f] if held else []
            it = ptr[k][~np.isin(ytr[ptr[k]], excl)]; iv = pva[k][~np.isin(yva[pva[k]], excl)]
            ytr_c = ytr[it].copy()
            if perm is not None and ds == 'C': ytr_c = perm[ytr_c]
            mu = Xtr[it].mean(0); sd = safe_sd(Xtr[it])
            tf = (lambda X, mu=mu, sd=sd: np.clip((X - mu) / sd, -ZCLIP, ZCLIP).astype(np.float32))
            cl.append(dict(cid=cid, t=ds, ds=ds, it=it, iv=iv, tf=tf, excl=excl, ytr_c=ytr_c,
                           Xtr=Xtr, Xva=Xva, yva=yva, Xte=Xte, yte=yte))
    test_for = {'both': [c['cid'] for c in cl], 'ton_only': ['T1', 'T2', 'T3'], 'perm_ton_only': ['T1', 'T2', 'T3'],
                'cic_only': ['C1', 'C2', 'C3'], 'pos_t1': ['T1']}[cond]

    def fuse(sv, st, nv):
        zv = [robust_z(sv[k], sv[k][nv]) for k in ('clf', 'rec')]; zt = [robust_z(st[k], sv[k][nv]) for k in ('clf', 'rec')]
        sv['fused'] = (zv[0] + zv[1]) / 2; st['fused'] = (zt[0] + zt[1]) / 2

    def record(method, c, sv, st, r):
        if c['cid'] not in test_for: return
        for sk in st:
            m = metrics(sv[sk], c['yva'][c['iv']], st[sk], c['yte'], [f], c['excl'] if c['excl'] else [f])
            rows.append(dict(exp='x', cond=cond, fam=fam, seed=seed, method=method, client=c['cid'], testbed=c['ds'],
                             zd_for_client=bool(c['excl']), score=sk, round=r, **m))

    for method in methods:
        t0 = time.time()
        if method in METHODS6:
            for c in cl:
                c['Xt'] = torch.from_numpy(c['tf'](c['Xtr'][c['it']])); c['yt'] = torch.from_numpy(c['ytr_c']).long()
                c['cw'] = class_weights_k(c['ytr_c'], XK)
            snaps, _ = train_fl6(method, cl, seed, rounds, lr, lam, [rounds], XK)
            for k, c in enumerate(cl):
                net = snaps[rounds][k]; sv = nn_scores(net, c['tf'](c['Xva'][c['iv']])); st = nn_scores(net, c['tf'](c['Xte']))
                fuse(sv, st, c['yva'][c['iv']] == 0); record(method, c, sv, st, rounds)
        elif method == 'rf_fused':
            from sklearn.ensemble import RandomForestClassifier
            for ds in ['T', 'C']:
                ks = [c for c in cl if c['ds'] == ds]; Xtr = ks[0]['Xtr']
                it = np.concatenate([c['it'] for c in ks]); yy = np.concatenate([c['ytr_c'] for c in ks])
                mu = Xtr[it].mean(0); sd = safe_sd(Xtr[it]); tf = lambda X: np.clip((X - mu) / sd, -ZCLIP, ZCLIP).astype(np.float32)
                rf = RandomForestClassifier(n_estimators=50, max_samples=0.5, min_samples_leaf=2, n_jobs=1, random_state=seed).fit(tf(Xtr[it]), (yy != 0).astype(int))
                ae = fedzd2.train_central(tf(Xtr[it][yy == 0]), yy[yy == 0], seed, rounds, lr, [rounds], ae_only=True)[rounds]
                for c in ks:
                    Xv = tf(c['Xva'][c['iv']]); Xt = tf(c['Xte'])
                    sv = {'clf': rf.predict_proba(Xv)[:, 1], 'rec': nn_scores(ae, Xv)['rec']}
                    st = {'clf': rf.predict_proba(Xt)[:, 1], 'rec': nn_scores(ae, Xt)['rec']}
                    fuse(sv, st, c['yva'][c['iv']] == 0); record(method, c, sv, st, rounds)
        for r_ in rows:
            if r_['method'] == method and 'sec' not in r_: r_['sec'] = round(time.time() - t0, 1)
    return rows


def x_jobs():
    J = []
    for seed in range(3):
        for fam in XFOLDS:
            J.append(('both', fam, seed, ['local', 'fedavg', 'fedprox', 'fedproto', 'feddtl', 'rf_fused']))
            for cond in ['ton_only', 'cic_only', 'perm_ton_only']:
                J.append((cond, fam, seed, ['fedproto', 'feddtl']))
            J.append(('pos_t1', fam, seed, ['fedavg', 'feddtl']))
    return J


def x_jobs_review():
    """Added after the internal review (not in plan_v6.md): FedDTL without prototypes across testbeds,
    and the same-testbed positive control for FedProto."""
    J = []
    for seed in range(3):
        for fam in XFOLDS:
            for cond in ['both', 'ton_only', 'cic_only']: J.append((cond, fam, seed, ['feddtl_noproto']))
            J.append(('pos_t1', fam, seed, ['fedproto']))
    return J


def run_x_jobs(i, n, res=C + "results_v6/x/", jobs=None):
    os.makedirs(res, exist_ok=True); D = load_x()
    for (cond, fam, seed, methods) in (jobs or x_jobs())[i::n]:
        for m in methods:
            f = res + f"x_{cond}_{fam}_s{seed}_{m}.json"
            if os.path.exists(f): continue
            rows = run_x(cond, fam, seed, [m], D=D)
            json.dump(rows, open(f + ".tmp", "w")); os.replace(f + ".tmp", f); print("x", i, "done", os.path.basename(f), flush=True)
