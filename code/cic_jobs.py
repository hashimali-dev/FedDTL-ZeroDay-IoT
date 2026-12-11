"""Job lists for the CICIoT2023 replication; run as worker(i, n, which, **cfg) in fresh kernels."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fedzd_cic as fc

ALL11 = ['local', 'fedavg', 'fedprox', 'fedavg_union', 'fedproto', 'fedae', 'feddtl', 'central', 'rf', 'rf_fused', 'iforest']
E3M = ['local', 'fedavg', 'fedavg_union', 'feddtl', 'feddtl_intra', 'fedproto']
CK_TUNE = [5, 10, 20, 30, 50, 75, 100]


def jobs(which, R=None, lr=None, lam=None):
    J = []
    if which == 'tune':
        for fam in ['volumetric', 'web', 'recon']:
            for l in (1e-3, 3e-3):
                for m in ['local', 'fedavg', 'feddtl', 'central']:
                    J.append(('tune', fam, 100, 0.5, [m], 100, l, 0.1, CK_TUNE, False))
            for lm in (0.0, 0.01, 1.0):
                J.append(('tune', fam, 100, 0.5, ['feddtl'], 100, 1e-3, lm, CK_TUNE, False))
    elif which == 'main':
        for seed in range(5):
            for fam in fc.PRIMARY_FOLDS:
                for m in ALL11:
                    J.append(('main', fam, seed, 0.5, [m], R, lr, lam, [20, R], True))
    elif which == 'transfer':
        for seed in range(3):
            for fam in fc.PRIMARY_FOLDS:
                for m in E3M:
                    J.append(('transfer', fam, seed, 0.5, [m], R, lr, lam, [R], False))
    elif which == 'sens7':
        for seed in range(3):
            for fam in ['ddos', 'dos']:
                for m in ['local', 'fedavg', 'fedprox', 'fedavg_union', 'feddtl', 'rf_fused']:
                    J.append(('main', fam, seed, 0.5, [m], R, lr, lam, [R], False))
    elif which in ('iat', 'iat2'):
        for seed in range(3):
            for fam in fc.PRIMARY_FOLDS:
                for m in ['local', 'fedprox', 'fedavg_union', 'feddtl', 'rf_fused']:
                    J.append(('main', fam, seed, 0.5, [m], R, lr, lam, [R], False))
    return J


def worker(i, n, which, R=None, lr=None, lam=None):
    with_iat = which in ('iat', 'iat2')
    sub = {'iat': "results_cic_iat/", 'iat2': "results_cic_iat_aligned/"}.get(which, "results_cic/")
    fc.install(with_iat=with_iat, res_sub=sub, aligned=(which == 'iat2'))
    import fedzd2
    J = jobs(which, R, lr, lam)[i::n]
    fedzd2.run_jobs(J, f"w{i}", 'main' if which in ('iat', 'iat2') else which)


if __name__ == '__main__':
    a = sys.argv
    worker(int(a[1]), int(a[2]), a[3], *(float(x) if '.' in x or 'e' in x else int(x) for x in a[4:]))
