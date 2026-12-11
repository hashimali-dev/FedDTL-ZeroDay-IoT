"""FedDTL experiments: federated deep transfer learning for unseen-attack-family (zero-day)
intrusion detection across IoT clients with heterogeneous feature spaces (TON_IoT network data).
All numbers in the paper come from runs of this file."""
import os, json, pickle, time, hashlib
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import RandomForestClassifier, IsolationForest

torch.set_num_threads(1)
W = os.environ.get("CS_WORKDIR", ".")
C = W + "/.cache/"
RES = C + "results_v3/"


def safe_sd(X):
    """Standard deviation with a floor: a column constant on a client's training data is
    centred but not inflated (prevents unseen values from exploding to ~1e6)."""
    sd = X.std(0); sd[sd < 1e-3] = 1.0
    return sd


ZCLIP = 10.0
CLASSES = ['normal', 'ddos', 'dos', 'scanning', 'injection', 'xss', 'password', 'ransomware', 'backdoor', 'mitm']
CI = {c: i for i, c in enumerate(CLASSES)}
K = len(CLASSES)
FAMILIES = {'ddos': ['ddos', 'dos'], 'scanning': ['scanning'], 'injection': ['injection'], 'xss': ['xss'],
            'password': ['password'], 'ransomware': ['ransomware'], 'backdoor': ['backdoor']}
VIEWS = {'A': ['conn'], 'B': ['conn', 'dns'], 'C': ['conn', 'dns', 'http', 'weird']}
CLIENTS = [('A1', 'A'), ('A2', 'A'), ('B1', 'B'), ('B2', 'B'), ('C1', 'C'), ('C2', 'C')]
CAPS = {'train': (20000, 6000), 'val': (4000, 1300), 'test': (4000, 1300)}
DROP = ['ts', 'src_ip', 'dst_ip', 'src_port', 'dst_port', 'dns_query', 'ssl_version', 'ssl_cipher', 'ssl_resumed',
        'ssl_established', 'ssl_subject', 'ssl_issuer', 'http_uri', 'http_user_agent', 'weird_addl', 'label', 'type']
CAT = ['proto', 'service', 'conn_state', 'http_method', 'http_version', 'http_orig_mime_types', 'http_resp_mime_types',
       'weird_name', 'weird_notice', 'dns_AA', 'dns_RD', 'dns_RA', 'dns_rejected']


def group_of(col):
    if col.startswith('dns_'): return 'dns'
    if col.startswith('http_'): return 'http'
    if col.startswith('weird_'): return 'weird'
    return 'conn'


# ----------------------------------------------------------------------------- data
def prepare():
    path = C + "proc/ton_v3.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    raw = C + "ton_iot_train_test_network.csv"
    sha = hashlib.sha256(open(raw, "rb").read()).hexdigest()
    ton = pd.read_csv(raw, low_memory=False, encoding="utf-8-sig")
    ton['y'] = ton['type'].str.lower()
    num = [c for c in ton.columns if c not in DROP + CAT + ['y']]
    for c in num:
        if not pd.api.types.is_numeric_dtype(ton[c]):
            ton[c] = pd.to_numeric(ton[c].astype(str).replace({'-': np.nan}), errors='coerce')
    for c in CAT:
        ton[c] = ton[c].astype(str)
    # per-class chronological split (70/15/15 by timestamp)
    ton['split'] = ''
    for cl, g in ton.groupby('y'):
        g = g.sort_values('ts', kind='stable'); n = len(g); a, b = int(.7 * n), int(.85 * n)
        ton.loc[g.index[:a], 'split'] = 'train'; ton.loc[g.index[a:b], 'split'] = 'val'; ton.loc[g.index[b:], 'split'] = 'test'
    tr = ton['split'] == 'train'
    cols, names = [], []
    for c in num:
        v = ton[c].astype(float).fillna(0).values; cols.append(np.sign(v) * np.log1p(np.abs(v))); names.append(c)
    # categorical vocabulary fitted on BENIGN training traffic only, so no attack family
    # (in particular a held-out one) can create its own indicator column
    trb = tr & (ton['y'] == 'normal')
    for c in CAT:
        for val in ton.loc[trb, c].value_counts().index[:10]:
            cols.append((ton[c].values == val).astype(float)); names.append(f"{c}={val}")
    X = np.column_stack(cols).astype(np.float32)
    keep = X[tr.values].std(0) > 0
    X = X[:, keep]; names = [n for n, k in zip(names, keep) if k]
    y = ton['y'].map(CI).values; split = ton['split'].values
    stats = {'raw_rows': len(ton), 'raw_sha256': sha}
    key = pd.util.hash_pandas_object(pd.DataFrame(np.round(X, 5)), index=False).values
    out = {}
    seen = set(); rng = np.random.default_rng(0)
    for sp in ['train', 'val', 'test']:
        idx = np.where(split == sp)[0]
        stats[sp + '_before_dedup'] = len(idx)
        kl = pd.DataFrame({'k': key[idx], 'y': y[idx]})
        stats[sp + '_keys_with_conflicting_labels'] = int((kl.groupby('k')['y'].nunique() > 1).sum())
        u = ~pd.Series(key[idx]).duplicated().values
        cross = np.array([k in seen for k in key[idx]])
        stats[sp + '_removed_as_seen_in_earlier_split_by_class'] = {CLASSES[c]: int((cross & u & (y[idx] == c)).sum()) for c in range(K)}
        u &= ~cross
        idx = idx[u]; stats[sp + '_after_dedup'] = len(idx)
        seen |= set(key[idx])
        sel = []
        for c in range(K):
            ic = idx[y[idx] == c]; cap = CAPS[sp][0] if c == 0 else CAPS[sp][1]
            if len(ic) > cap: ic = rng.choice(ic, cap, replace=False)
            sel.append(np.sort(ic))
        idx = np.concatenate(sel)
        out[sp] = (X[idx], y[idx])
        stats[sp + '_final'] = {CLASSES[c]: int((y[idx] == c).sum()) for c in range(K)}
    groups = np.array([group_of(n.split('=')[0]) for n in names])
    d = {'data': out, 'names': names, 'groups': groups, 'stats': stats}
    pickle.dump(d, open(path, "wb"))
    return d


def view_cols(groups, v):
    return np.where(np.isin(groups, VIEWS[v]))[0]


def partition(ytr, yva, seed, alpha):
    rng = np.random.default_rng(1000 + seed)
    tr = [[] for _ in CLIENTS]; va = [[] for _ in CLIENTS]
    for c in range(K):
        p = rng.dirichlet(alpha * np.ones(len(CLIENTS)))
        if c == 0: p = 0.5 * p + 0.5 / len(CLIENTS)   # guarantee benign traffic on every client
        for yy, dst in [(ytr, tr), (yva, va)]:
            ic = np.where(yy == c)[0]; rng.shuffle(ic)
            cuts = (np.cumsum(p)[:-1] * len(ic)).astype(int)
            for k, part in enumerate(np.split(ic, cuts)): dst[k].append(part)
    return [np.concatenate(t) for t in tr], [np.concatenate(v) for v in va]


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(s, d, h=128, z=64, k=K):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, z), nn.ReLU())
        s.bb = nn.Sequential(nn.Linear(z, z), nn.ReLU())
        s.head = nn.Linear(z, k)
        s.dec = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, d))

    def forward(s, x):
        z = s.enc(x); return z, s.head(s.bb(z)), s.dec(z)


GROUPS_ALL = ['enc', 'bb', 'head', 'dec']
METHODS = {
    # name: (sharing scope for shared groups, shared groups, prox mu, prototype alignment, ae_only, input='view'|'union')
    'local':          dict(scope=None,   groups=[],               mu=0,    proto=None,   ae_only=False, inp='view'),
    'fedavg':         dict(scope='type', groups=GROUPS_ALL,       mu=0,    proto=None,   ae_only=False, inp='view'),
    'fedprox':        dict(scope='type', groups=GROUPS_ALL,       mu=0.01, proto=None,   ae_only=False, inp='view'),
    'fedavg_union':   dict(scope='all',  groups=GROUPS_ALL,       mu=0,    proto=None,   ae_only=False, inp='union'),
    'fedae':          dict(scope='type', groups=['enc', 'dec'],   mu=0,    proto=None,   ae_only=True,  inp='view'),
    'feddtl':         dict(scope='all',  groups=['bb', 'head'],   mu=0,    proto='all',  ae_only=False, inp='view'),
    'feddtl_noproto': dict(scope='all',  groups=['bb', 'head'],   mu=0,    proto=None,   ae_only=False, inp='view'),
    'feddtl_intra':   dict(scope='type', groups=['bb', 'head'],   mu=0,    proto='type', ae_only=False, inp='view'),
}
LAM_P = 0.1


def sets_for(scope):
    if scope is None: return [[i] for i in range(len(CLIENTS))]
    if scope == 'all': return [list(range(len(CLIENTS)))]
    types = sorted(set(t for _, t in CLIENTS))
    return [[i for i, (_, t) in enumerate(CLIENTS) if t == ty] for ty in types]


def grp_params(net, g):
    return list(getattr(net, g).parameters())


def train_federated(method, cl, seed, rounds=20, bs=256, lr=1e-3):
    cfg = METHODS[method]
    torch.manual_seed(seed)
    nets = [Net(c['Xt'].shape[1]) for c in cl]
    shared_sets = sets_for(cfg['scope'])
    for S in shared_sets:   # identical init of shared groups inside each sharing set
        for g in cfg['groups']:
            for i in S[1:]:
                for p, q in zip(grp_params(nets[i], g), grp_params(nets[S[0]], g)): p.data.copy_(q.data)
    opts = [torch.optim.Adam(n.parameters(), lr=lr) for n in nets]
    proto_sets = sets_for(cfg['proto']) if cfg['proto'] else None
    P = [None] * len(cl)
    gen = np.random.default_rng(seed)
    for r in range(rounds):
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
                if P[i] is not None:
                    Pm, avail = P[i]
                    a = avail[yb]
                    if a.any(): loss = loss + LAM_P * ((z[a] - Pm[yb[a]]) ** 2).sum(1).mean()
                if ref is not None:
                    loss = loss + cfg['mu'] / 2 * sum(((p - q) ** 2).sum() for p, q in zip(n.parameters(), ref[i]))
                if not loss.requires_grad:   # e.g. an autoencoder batch with no benign rows
                    continue
                o.zero_grad(); loss.backward(); o.step()
        # server aggregation (sample-weighted FedAvg) of shared groups
        for S in shared_sets:
            if len(S) < 2 or not cfg['groups']: continue
            w = np.array([len(cl[i]['yt']) for i in S], float); w /= w.sum()
            for g in cfg['groups']:
                plist = [grp_params(nets[i], g) for i in S]
                for j in range(len(plist[0])):
                    avg = sum(wk * plist[k][j].data for k, wk in enumerate(w))
                    for k in range(len(S)): plist[k][j].data.copy_(avg)
        # class-prototype exchange for latent-space alignment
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
    # communication: floats per client per round (upload + download)
    nshared = sum(sum(p.numel() for p in grp_params(nets[0], g)) for g in cfg['groups']) if cfg['scope'] else 0
    comm = 2 * (nshared + (K * 64 + K if proto_sets else 0))
    return nets, comm


def train_central(Xtr, ytr, seed, epochs=20, bs=256, lr=1e-3):
    torch.manual_seed(seed); n = Net(Xtr.shape[1]); o = torch.optim.Adam(n.parameters(), lr=lr)
    X = torch.from_numpy(Xtr); y = torch.from_numpy(ytr).long(); cw = class_weights(ytr)
    gen = np.random.default_rng(seed)
    for e in range(epochs):
        perm = torch.from_numpy(gen.permutation(len(y)))
        for s in range(0, len(y), bs):
            b = perm[s:s + bs]; z, lg, rc = n(X[b]); loss = F.cross_entropy(lg, y[b], weight=cw)
            nm = y[b] == 0
            if nm.any(): loss = loss + F.mse_loss(rc[nm], X[b][nm])
            o.zero_grad(); loss.backward(); o.step()
    return n


def class_weights(y):
    cnt = np.bincount(y, minlength=K).astype(float)
    w = np.where(cnt > 0, np.sqrt(cnt.sum() / (K * np.maximum(cnt, 1))), 0.)
    return torch.tensor(w, dtype=torch.float32)


# ----------------------------------------------------------------------------- scoring / metrics
@torch.no_grad()
def nn_scores(net, X):
    z, lg, rc = net(torch.from_numpy(X))
    clf = (torch.logsumexp(lg[:, 1:], 1) - lg[:, 0]).numpy()
    rec = torch.log(((rc - torch.from_numpy(X)) ** 2).mean(1) + 1e-8).numpy()
    return {'clf': clf, 'rec': rec}


def robust_z(s, ref):
    med = np.median(ref); iqr = np.subtract(*np.percentile(ref, [75, 25])) + 1e-6
    return (s - med) / iqr


def add_fused(sv, st):
    """Fusion fixed a priori: mean of robust z-scores, standardised on validation benign traffic only."""
    nv = sv['_normal']
    zv = [robust_z(sv[k], sv[k][nv]) for k in ('clf', 'rec')]
    zt = [robust_z(st[k], sv[k][nv]) for k in ('clf', 'rec')]
    sv['fused'] = (zv[0] + zv[1]) / 2; st['fused'] = (zt[0] + zt[1]) / 2


def metrics(s_val_norm, s_test, y_test, fam_idx, excluded_idx):
    thr1 = np.quantile(s_val_norm, 0.99); thr01 = np.quantile(s_val_norm, 0.999)
    nm = y_test == 0; fm = np.isin(y_test, fam_idx); km = (~nm) & (~np.isin(y_test, excluded_idx))
    out = {'zd_dr@1': float((s_test[fm] > thr1).mean()), 'zd_dr@0.1': float((s_test[fm] > thr01).mean()),
           'fpr_test': float((s_test[nm] > thr1).mean()), 'n_zd': int(fm.sum())}
    yb = np.r_[np.zeros(nm.sum()), np.ones(fm.sum())]; sb = np.r_[s_test[nm], s_test[fm]]
    out['zd_auroc'] = float(roc_auc_score(yb, sb)); out['zd_auprc'] = float(average_precision_score(yb, sb))
    out['known_dr@1'] = float((s_test[km] > thr1).mean())
    tp = (s_test[km] > thr1).sum(); fp = (s_test[nm] > thr1).sum(); fn = km.sum() - tp
    out['known_f1'] = float(2 * tp / (2 * tp + fp + fn))
    return out


# ----------------------------------------------------------------------------- one experimental cell
def run_cell(exp, fam, seed, alpha, methods, D=None):
    D = D or prepare()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = D['data']['train'], D['data']['val'], D['data']['test']
    groups = D['groups']; full = np.arange(Xtr.shape[1])
    fam_idx = [CI[c] for c in FAMILIES[fam]]
    tr_parts, va_parts = partition(ytr, yva, seed, alpha)
    # exclusion: E1/E2/E4 remove the family from every client; E3 only from type-A clients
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
    rows = []
    def record(method, k, sv, st, comm=0, extra=None):
        c = cl[k]
        for sk in [s for s in st if not s.startswith('_')]:
            m = metrics(sv[sk][sv['_normal']], st[sk], yte, fam_idx, c['excl'])
            rows.append(dict(exp=exp, fam=fam, seed=seed, alpha=alpha, method=method, client=c['cid'], view=c['t'],
                             zd_for_client=bool(len(c['excl'])), score=sk, comm_floats_per_round=comm, **m, **(extra or {})))
    for method in methods:
        t0 = time.time()
        if method in METHODS:
            union = METHODS[method]['inp'] == 'union'
            for c in cl:
                c['Xt'] = torch.from_numpy(c['tf'](Xtr[c['it']], union=union)); c['yt'] = torch.from_numpy(ytr[c['it']]).long()
                c['cw'] = class_weights(ytr[c['it']])
            nets, comm = train_federated(method, cl, seed)
            for k, c in enumerate(cl):
                sv = nn_scores(nets[k], c['tf'](Xva[c['iv']], union=union)); sv['_normal'] = yva[c['iv']] == 0
                st = nn_scores(nets[k], c['tf'](Xte, union=union))
                if METHODS[method]['ae_only']:
                    sv = {'rec': sv['rec'], '_normal': sv['_normal']}; st = {'rec': st['rec']}
                else:
                    add_fused(sv, st)
                record(method, k, sv, st, comm)
        elif method in ('central', 'rf', 'iforest'):
            for v in VIEWS:
                ks = [k for k, (_, t) in enumerate(CLIENTS) if t == v]
                cols = view_cols(groups, v)
                it = np.concatenate([cl[k]['it'] for k in ks]); mu = Xtr[it][:, cols].mean(0); sd = safe_sd(Xtr[it][:, cols])
                tf = lambda X: np.clip((X[:, cols] - mu) / sd, -ZCLIP, ZCLIP).astype(np.float32)
                if method == 'central':
                    net = train_central(tf(Xtr[it]), ytr[it], seed)
                elif method == 'rf':
                    rf = RandomForestClassifier(n_estimators=50, max_samples=0.5, min_samples_leaf=2, n_jobs=1, random_state=seed)
                    rf.fit(tf(Xtr[it]), (ytr[it] != 0).astype(int))
                else:
                    iso = IsolationForest(n_estimators=100, random_state=seed).fit(tf(Xtr[it][ytr[it] == 0]))
                for k in ks:
                    Xv = tf(Xva[cl[k]['iv']]); Xt = tf(Xte); nv = yva[cl[k]['iv']] == 0
                    if method == 'central':
                        sv = nn_scores(net, Xv); st = nn_scores(net, Xt); sv['_normal'] = nv; add_fused(sv, st)
                    elif method == 'rf':
                        sv = {'clf': rf.predict_proba(Xv)[:, 1], '_normal': nv}; st = {'clf': rf.predict_proba(Xt)[:, 1]}
                    else:
                        sv = {'rec': -iso.score_samples(Xv), '_normal': nv}; st = {'rec': -iso.score_samples(Xt)}
                    record(method, k, sv, st)
        for r in rows:
            if r['method'] == method and 'sec' not in r: r['sec'] = round(time.time() - t0, 1)
    return rows


def run_jobs(jobs, tag):
    os.makedirs(RES, exist_ok=True); D = prepare()
    for (exp, fam, seed, alpha, methods) in jobs:
        f = RES + f"{exp}_{fam}_s{seed}_a{alpha}.json"
        if os.path.exists(f): continue
        rows = run_cell(exp, fam, seed, alpha, methods, D)
        json.dump(rows, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
        print(tag, "done", f, flush=True)
