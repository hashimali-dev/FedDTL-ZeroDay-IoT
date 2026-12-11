import json, glob, os, sys
C = os.environ.get('CS_WORKDIR', '.') + '/.cache/'
pairs = [(C + 'results_v4/msp_pilot/', C + 'results_v4/final/'), (C + 'results_cic/msp_pilot/', C + 'results_cic/main/')]
worst = 0; n = 0
for new, old in pairs:
    for f in sorted(glob.glob(new + '*.json')):
        A = json.load(open(f)); B = json.load(open(old + os.path.basename(f)))
        key = lambda r: (r['method'], r['client'], r['score'], r['round'])
        Bd = {key(r): r for r in B}
        for r in A:
            if r['score'] not in ('clf', 'rec', 'fused'): continue
            b = Bd[key(r)]
            for m in ('zd_dr@1', 'zd_auroc', 'fpr_test', 'known_f1'):
                d = abs(r[m] - b[m]); worst = max(worst, d); n += 1
print('compared', n, 'values; max abs difference', worst)
