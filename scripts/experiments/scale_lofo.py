"""固定测试家族的训练规模曲线；按训练家族嵌套抽样。"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from scripts.experiments import expand_lofo_grid as grid


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def study(out, data):
    result = []
    roster = []
    for (name, budget, p), instances in sorted(data.items()):
        if name.startswith("wide") and p != 18:
            continue
        d = [instances[i] for i in sorted(instances)]
        fam = np.array([r[3] for r in d])
        X = np.array([sum(r[4], []) for r in d])
        full, route = (np.array([r[col] for r in d]) for col in (5, 6))
        base = 0 if p == 2 else grid.NINE.index(grid.N)
        default = full[:, base]
        target = default[:, None]-route
        assert np.allclose(target[:, base], 0)
        families = sorted(set(fam))
        for r in d:
            roster.append(dict(design=name, instance=r[0], source=r[1], seed=r[2], family=r[3]))
        for f in families:
            test = np.flatnonzero(fam == f)
            for s in (17, 42, 73):
                rng = np.random.default_rng(s)
                order = [rng.permutation(np.flatnonzero(fam == h)) for h in families if h != f]
                for frac in (.125, .25, .5, 1.):
                    if frac == 1 and s != 17:
                        continue
                    tr = np.sort(np.concatenate([v[:math.ceil(len(v)*frac)] for v in order]))
                    w = np.array([1 / np.sum(fam[tr] == h) for h in fam[tr]])
                    fixed = np.average(full[tr], axis=0, weights=w).argmin()
                    model = ExtraTreesRegressor(n_estimators=80, min_samples_leaf=8,
                                                random_state=42, n_jobs=1)
                    model.fit(X[tr], target[tr], sample_weight=w)
                    y = model.predict(X[test])
                    j = y.argmax(1)
                    j[y.max(1) <= 1e-10] = base
                    chosen = route[test,j]
                    gain = default[test]-chosen
                    result.append(dict(design=name, pool=p, budget=budget, family=f, sample_seed=s,
                        fraction=frac, ntrain=len(tr), ntest=len(test), gain=gain.mean(),
                        gain_fixed=(full[test,fixed]-chosen).mean(), harm=(gain < -1e-10).mean(),
                        oracle=target[test].max(1).mean(), switch=(j!=base).mean()))
        print(name, len(d), len(families), flush=True)
    write(out/"folds.csv", result)
    write(out/"roster.csv", roster)
    import pandas as pd
    scores = pd.DataFrame(result)
    cols = ["gain","gain_fixed","harm","oracle","switch"]
    by_seed = scores.groupby(["design","fraction","sample_seed"])[cols].mean()
    by_seed.to_csv(out/"macro_by_seed.csv")
    by_seed.groupby(["design","fraction"]).mean().to_csv(out/"macro.csv")
    a = {i for i in data["nine_K5",30,9]}
    assert a == set(data["nine_K10",30,9]) == set(data["nine_K15",30,9])


if __name__ == "__main__":
    grid.DESIGNS = [
        ("broad8", 8, [8], grid.TWO, grid.P, 3),
        ("wide10", 10, [10], grid.ALL, grid.N, 5),
        ("wide30", 30, [30], grid.ALL, grid.N, 5),
        *[(f"nine_K{k}",30,[30],grid.NINE,grid.N,k) for k in (5,10,15)],
    ]
    extra = sorted((grid.R/"expansion_20261110_budget30").glob("*/run_summary.jsonl"))
    grid.run(Path(sys.argv[1]).resolve(), study, extra_files=extra)
