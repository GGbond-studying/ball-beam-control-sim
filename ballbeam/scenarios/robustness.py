import numpy as np
from ..sim.runner import run_scenario
from .task3_seq import target_fn, task3_metrics
from ..model.params import Params


def robustness_sweep(factory, mu_rs_mult=(0.5, 1.0, 2.0),
                     vib_sigma_mult=(1.0,), seed=1):
    """参数鲁棒性扫描：mu_rs / vib_sigma 倍率组合下跑任务 3。"""
    rows = []
    for m in mu_rs_mult:
        for v in vib_sigma_mult:
            p = Params()
            p.mu_rs = p.mu_rs * m
            p.mu_rr = p.mu_rr * m
            p.vib_sigma = p.vib_sigma * v
            res = run_scenario(factory(), p, target_fn, 7.0, seed=seed)
            rows.append({"mu_rs_mult": m, "vib_sigma_mult": v, **task3_metrics(res)})
    return rows


def robustness_table(factory, mu_rs_mult=(0.5, 1.0, 2.0),
                     vib_sigma_mult=(0.5, 1.0, 2.0), seed=1):
    """二维表（行=mu_rs 倍率，列=vib_sigma 倍率），值为 e_hold_5cm。"""
    p0 = Params()
    table = np.zeros((len(mu_rs_mult), len(vib_sigma_mult)))
    for i, m in enumerate(mu_rs_mult):
        for j, v in enumerate(vib_sigma_mult):
            p = Params()
            p.mu_rs = p0.mu_rs * m
            p.mu_rr = p0.mu_rr * m
            p.vib_sigma = p0.vib_sigma * v
            res = run_scenario(factory(), p, target_fn, 7.0, seed=seed)
            met = task3_metrics(res)
            table[i, j] = met["e_hold_5cm"] * 100  # cm
    return table, mu_rs_mult, vib_sigma_mult
