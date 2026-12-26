import csv
import os
import numpy as np
from .task3_seq import run_task3, task3_metrics

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")


def compare_algorithms(algorithms, seed=1):
    out = {}
    for name, factory in algorithms.items():
        res = run_task3(factory(), seed=seed)
        out[name] = task3_metrics(res)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "compare_task3.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm"] + list(next(iter(out.values())).keys()))
        for name, m in out.items():
            w.writerow([name] + [f"{v:.4f}" for v in m.values()])
    return out


def plot_comparison(results, path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = path or os.path.join(RESULTS_DIR, "compare_task3.png")
    names = list(results.keys())
    keys = ["e_hold_5cm", "e_hold_0", "e_hold_neg5", "settle_5cm"]
    x = np.arange(len(keys))
    w = 0.8 / len(names)
    for i, name in enumerate(names):
        vals = [results[name][k] * 100 for k in keys]
        plt.bar(x + i * w, vals, w, label=name)
    plt.xticks(x + w * (len(names) - 1) / 2, ["e@5cm", "e@0", "e@-5cm", "settle(5cm)"])
    plt.ylabel("cm / s")
    plt.legend()
    plt.title("Task-3 algorithm comparison")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path
