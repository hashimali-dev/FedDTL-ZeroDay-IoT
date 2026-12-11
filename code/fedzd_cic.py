"""FedDTL replication on CICIoT2023 (official per-class CSV release, cicresearch.ca, 39 features).
Reuses the models, training, scoring and metrics of fedzd.py / fedzd2.py unchanged; only the data
preparation, class/family definitions and feature views are replaced.

Pre-specified before any CICIoT2023 run (plan approved 2026-12-10):
  * classes (head) = benign + 7 attack categories of the dataset paper: ddos, dos, mirai, recon,
    spoofing, web, bruteforce (family-level head; sub-types are pooled).
  * primary folds (6): volumetric = ddos + dos held out together (as ddos + dos in TON_IoT), mirai,
    recon, spoofing, web, bruteforce. Sensitivity: ddos alone and dos alone (the 7-category split).
  * split: per sub-type, parts concatenated in file order, contiguous 70/15/15 by row order.
  * IAT is dropped (capture-time artefact); sensitivity variant with_iat=True keeps it.
  * views (nested): A = flags, protocol indicators, Protocol Type (23); B = A + Header_Length,
    Time_To_Live, Rate, flag counts (30); C = B + packet-size statistics (38).
  * caps per split: benign 20000/4000/4000, each attack family 6000/1300/1300, allocated equally
    across its sub-types (unused quota redistributed).
  * a held-out family with fewer than 50 test records after dedup is excluded from primary tests.
  * same selection rule as fedzd2 (validation only), tuning folds: volumetric, web, recon.
  * primary comparators: FedProx, FedAvg-Union, RF + benign AE, Local; TOST margin +-0.05.
"""
import os, glob, pickle, hashlib
import numpy as np, pandas as pd
import fedzd, fedzd2

C = fedzd.C
RAW = C + "cic_raw/"
CLASSES = ['normal', 'ddos', 'dos', 'mirai', 'recon', 'spoofing', 'web', 'bruteforce']
CI = {c: i for i, c in enumerate(CLASSES)}
K = len(CLASSES)
SUB2FAM = {'Benign_Final': 'normal', 'Mirai-greeth_flood': 'mirai', 'Mirai-greip_flood': 'mirai',
           'Mirai-udpplain': 'mirai', 'MITM-ArpSpoofing': 'spoofing', 'DNS_Spoofing': 'spoofing',
           'Recon-HostDiscovery': 'recon', 'Recon-OSScan': 'recon', 'Recon-PingSweep': 'recon',
           'Recon-PortScan': 'recon', 'VulnerabilityScan': 'recon', 'SqlInjection': 'web', 'XSS': 'web',
           'CommandInjection': 'web', 'BrowserHijacking': 'web', 'Backdoor_Malware': 'web',
           'Uploading_Attack': 'web', 'DictionaryBruteForce': 'bruteforce'}
FAMILIES = {'volumetric': ['ddos', 'dos'], 'mirai': ['mirai'], 'recon': ['recon'], 'spoofing': ['spoofing'],
            'web': ['web'], 'bruteforce': ['bruteforce'], 'ddos': ['ddos'], 'dos': ['dos']}
PRIMARY_FOLDS = ['volumetric', 'mirai', 'recon', 'spoofing', 'web', 'bruteforce']
G1 = ['Protocol Type', 'fin_flag_number', 'syn_flag_number', 'rst_flag_number', 'psh_flag_number', 'ack_flag_number',
      'ece_flag_number', 'cwr_flag_number', 'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 'TCP', 'UDP',
      'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC']
G2 = ['Header_Length', 'Time_To_Live', 'Rate', 'ack_count', 'syn_count', 'fin_count', 'rst_count']
G3 = ['Tot sum', 'Min', 'Max', 'AVG', 'Std', 'Tot size', 'Number', 'Variance']
VIEWS = {'A': ['g1'], 'B': ['g1', 'g2'], 'C': ['g1', 'g2', 'g3']}
CAPS = {'train': (20000, 6000), 'val': (4000, 1300), 'test': (4000, 1300)}


def family_of(sub):
    if sub in SUB2FAM: return SUB2FAM[sub]
    if sub.startswith('DDoS-'): return 'ddos'
    if sub.startswith('DoS-'): return 'dos'
    raise KeyError(sub)


def group_of(col):
    return 'g1' if col in G1 else 'g2' if col in G2 else 'g3' if col in G3 else 'iat'


def load_raw():
    """All downloaded files; per sub-type the parts in file-name order. Returns frame + file hashes."""
    frames, hashes = [], {}
    for d in sorted(os.listdir(RAW)):
        if not os.path.isdir(RAW + d): continue
        for i, f in enumerate(sorted(glob.glob(RAW + d + "/*.csv"))):
            hashes[d + "/" + os.path.basename(f)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
            df = pd.read_csv(f, dtype=np.float32)
            df['sub'] = d; df['part'] = i; df['row'] = np.arange(len(df))
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df['fam'] = df['sub'].map(family_of)
    return df, hashes


WIN10_FAMS = ['normal', 'recon', 'spoofing', 'web', 'bruteforce']
MEAN_AGG = G1 + ['Header_Length', 'Time_To_Live', 'Rate', 'ack_count', 'syn_count', 'fin_count', 'rst_count', 'IAT']


def aggregate10(df):
    """v6 window test: for benign and the window-10 attack types, merge each run of 10 consecutive rows of a
    file into one pseudo-window of about 100 packets: averaged features by mean, Tot sum and Number by sum,
    Min by min, Max by max, AVG = Tot sum / Number. Std, Variance and Tot size do not aggregate exactly
    and are dropped from every record in this variant. Incomplete trailing groups are dropped."""
    w = df['fam'].isin(WIN10_FAMS).values
    a = df[w].copy(); a['g'] = a['row'] // 10
    agg = {c: 'mean' for c in MEAN_AGG}; agg.update({'Tot sum': 'sum', 'Number': 'sum', 'Min': 'min', 'Max': 'max', 'row': 'size'})
    g = a.groupby(['sub', 'part', 'g'], sort=True).agg(agg).rename(columns={'row': 'n'}).reset_index()
    g = g[g['n'] == 10].drop(columns='n'); g['AVG'] = g['Tot sum'] / g['Number'].replace(0, np.nan)
    g['AVG'] = g['AVG'].fillna(0); g['row'] = g['g']; g = g.drop(columns='g'); g['fam'] = g['sub'].map(family_of)
    out = pd.concat([df[~w], g], ignore_index=True)
    for c in ['Std', 'Variance', 'Tot size']: out[c] = 0.0
    return out


def prepare(with_iat=False, aligned=False, agg=False, drop_number=False):
    """aligned=True (with_iat): rows selected exactly as in the main variant (dedup key and caps on the
    38 features without IAT), with the IAT column appended, so only the feature set differs."""
    path = C + f"proc/cic_v1{'_iat' if with_iat else ''}{'_aligned' if aligned else ''}{'_agg10' if agg else ''}{'_nonumber' if drop_number else ''}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    df, hashes = load_raw()
    if agg: df = aggregate10(df)
    feats = G1 + G2 + G3 + (['IAT'] if with_iat else [])
    if agg: feats = [f for f in feats if f not in ('Std', 'Variance', 'Tot size')]
    if drop_number: feats = [f for f in feats if f != 'Number']
    # contiguous 70/15/15 per sub-type, parts concatenated in file order
    df['split'] = ''
    for s, g in df.groupby('sub'):
        g = g.sort_values(['part', 'row'], kind='stable'); n = len(g); a, b = int(.7 * n), int(.85 * n)
        df.loc[g.index[:a], 'split'] = 'train'; df.loc[g.index[a:b], 'split'] = 'val'; df.loc[g.index[b:], 'split'] = 'test'
    V = df[feats].to_numpy(np.float32); V[~np.isfinite(V)] = 0.0
    X = (np.sign(V) * np.log1p(np.abs(V))).astype(np.float32); del V
    tr = (df['split'] == 'train').values
    keep = X[tr].std(0) > 0
    X = X[:, keep]; names = [n for n, k in zip(feats, keep) if k]
    y = df['fam'].map(CI).values; sub = df['sub'].values; split = df['split'].values
    stats = {'raw_rows': len(df), 'files_sha256': hashes, 'dropped_constant': [n for n, k in zip(feats, keep) if not k]}
    Xk = X[:, [i for i, n in enumerate(names) if n != 'IAT']] if aligned else X
    key = pd.util.hash_pandas_object(pd.DataFrame(np.round(Xk, 5)), index=False).values
    out, subs_out = {}, {}
    seen = set(); rng = np.random.default_rng(0)
    for sp in ['train', 'val', 'test']:
        idx = np.where(split == sp)[0]
        stats[sp + '_before_dedup'] = len(idx)
        kl = pd.DataFrame({'k': key[idx], 'y': y[idx]})
        stats[sp + '_keys_with_conflicting_labels'] = int((kl.groupby('k')['y'].nunique() > 1).sum())
        u = ~pd.Series(key[idx]).duplicated().values
        cross = np.isin(key[idx], np.fromiter(seen, dtype=key.dtype, count=len(seen))) if seen else np.zeros(len(idx), bool)
        stats[sp + '_removed_as_seen_in_earlier_split_by_class'] = {CLASSES[c]: int((cross & u & (y[idx] == c)).sum()) for c in range(K)}
        u &= ~cross
        idx = idx[u]; stats[sp + '_after_dedup'] = {CLASSES[c]: int((y[idx] == c).sum()) for c in range(K)}
        seen |= set(key[idx].tolist())
        sel = []
        for c in range(K):
            ic = idx[y[idx] == c]; cap = CAPS[sp][0] if c == 0 else CAPS[sp][1]
            if len(ic) <= cap: sel.append(np.sort(ic)); continue
            # equal allocation over sub-types, unused quota redistributed
            groups = {s: ic[sub[ic] == s] for s in np.unique(sub[ic])}
            quota = {s: 0 for s in groups}; left = cap
            while left > 0:
                open_ = [s for s in groups if quota[s] < len(groups[s])]
                if not open_: break
                share = max(1, left // len(open_))
                for s in open_:
                    add = min(share, len(groups[s]) - quota[s], left); quota[s] += add; left -= add
                    if left == 0: break
            sel.append(np.sort(np.concatenate([rng.choice(groups[s], quota[s], replace=False) for s in groups if quota[s] > 0])))
        idx = np.concatenate(sel)
        out[sp] = (X[idx], y[idx]); subs_out[sp] = sub[idx]
        stats[sp + '_final'] = {CLASSES[c]: int((y[idx] == c).sum()) for c in range(K)}
    groups = np.array([group_of(n) for n in names])
    d = {'data': out, 'names': names, 'groups': groups, 'stats': stats, 'subs': subs_out}
    os.makedirs(C + "proc", exist_ok=True)
    pickle.dump(d, open(path, "wb"))
    return d


def install(with_iat=False, res_sub="results_cic/", aligned=False, agg=False, drop_number=False):
    """Point fedzd/fedzd2 at CICIoT2023: class list, families, views, data, results folder."""
    for m in (fedzd, fedzd2):
        for nm, v in dict(CLASSES=CLASSES, CI=CI, K=K, FAMILIES=FAMILIES, VIEWS=VIEWS).items():
            if hasattr(m, nm): setattr(m, nm, v)
        m.prepare = (lambda: prepare(with_iat, aligned, agg, drop_number))
    fedzd.CLASSES = CLASSES
    fedzd.view_cols = lambda groups, v: np.where(np.isin(groups, VIEWS[v]))[0]
    fedzd2.view_cols = fedzd.view_cols
    if with_iat:   # IAT joins the richest group (view C only)
        fedzd.view_cols = lambda groups, v: np.where(np.isin(groups, VIEWS[v] + (['iat'] if v == 'C' else [])))[0]
        fedzd2.view_cols = fedzd.view_cols
    d = fedzd.Net.__init__.__defaults__
    fedzd.Net.__init__.__defaults__ = (d[0], d[1], K)
    fedzd2.RES = C + res_sub
