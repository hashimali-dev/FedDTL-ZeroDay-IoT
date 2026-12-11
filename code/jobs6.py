"""v6 run matrix (fixed in plan_v6.md before the runs). Usage: python jobs6.py STAGE i n"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TON_F6 = ['ddos', 'scanning', 'injection', 'xss', 'password', 'backdoor']
CIC_F6 = ['volumetric', 'mirai', 'recon', 'spoofing', 'web', 'bruteforce']
ABL = [('feddtl', 0.01), ('feddtl', 0.0), ('feddtl_bbonly', 0.01), ('fedproto', 0.01)]


def jobs(stage):
    J = []
    if stage == 'abl_ton':
        for s in range(3):
            for f in TON_F6:
                for m, lam in ABL: J.append(('abl', f, s, 0.5, [m], 75, 0.003, lam, [75], False))
    elif stage == 'abl_cic':
        for s in range(3):
            for f in CIC_F6:
                for m, lam in ABL + [('local', 0.01), ('fedprox', 0.01)]: J.append(('abl', f, s, 0.5, [m], 30, 0.003, lam, [30], False))
    elif stage == 'alpha_cic':
        for s in range(3):
            for a in (0.1, 5.0):
                for f in CIC_F6:
                    for m in ('feddtl', 'fedprox', 'local'): J.append(('alpha', f, s, a, [m], 30, 0.003, 0.01, [30], False))
    elif stage in ('win', 'nonum', 'win_neg'):
        for s in range(3):
            for f in (('recon', 'spoofing') if stage == 'win_neg' else ('volumetric', 'mirai')):
                for m in ('local', 'fedavg', 'fedprox', 'feddtl', 'rf_fused', 'central'):
                    J.append((stage, f, s, 0.5, [m], 30, 0.003, 0.01, [30], False))
    return J


def run(stage, i, n):
    import fedzd6
    if stage == 'x':
        return fedzd6.run_x_jobs(i, n)
    if stage == 'x2':
        return fedzd6.run_x_jobs(i, n, jobs=fedzd6.x_jobs_review())
    import fedzd, fedzd2
    if stage == 'abl_ton':
        fedzd2.RES = fedzd.C + "results_v6/ton/"
    else:
        import fedzd_cic as fc
        fc.install(res_sub={'abl_cic': "results_v6/cic/", 'alpha_cic': "results_v6/cic/", 'win': "results_v6/cic_agg10/", 'win_neg': "results_v6/cic_agg10/",
                            'nonum': "results_v6/cic_nonumber/"}[stage], agg=(stage in ('win', 'win_neg')), drop_number=(stage == 'nonum'))
    fedzd6.install_single()
    fedzd2.run_jobs(jobs(stage)[i::n], f"{stage}{i}", 'runs')


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
