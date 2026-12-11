import json, glob, os
import pandas as pd
W = os.environ.get('CS_WORKDIR', '.'); C = W + '/.cache/'
out = []
for ds, d, R, folds in [('TON_IoT', C + 'results_v4/msp_diag/', 75, ['ddos', 'scanning', 'injection', 'xss', 'password', 'backdoor']),
                        ('CICIoT2023', C + 'results_cic/msp_diag/', 30, ['volumetric', 'mirai', 'recon', 'spoofing', 'web', 'bruteforce'])]:
    rows = [r for f in glob.glob(d + '*.json') for r in json.load(open(f)) if r['score'] == 'pa' and r['round'] == R and r['fam'] in folds]
    df = pd.DataFrame(rows)
    g = df.groupby(['method', 'fam'])[['pa_val_benign', 'pa_test_benign', 'pa_test_family']].mean().groupby('method').mean()
    g['clients_over_1pct'] = df.assign(o=df.pa_val_benign > 0.01).groupby('method').o.mean()
    g.insert(0, 'dataset', ds); out.append(g.reset_index())
T = pd.concat(out); T.to_csv(W + '/results/tables/msp_energy_pred_attack_seed0.csv', index=False)
print(T.round(3).to_string())
