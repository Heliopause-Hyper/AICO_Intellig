"""固定测试算例，比较目标家族实测数据与经验固定行动。"""
import sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from scripts.experiments.scale_lofo import grid, write


def compare(out, data):
    result, preds = [], []
    d = [v for _,v in sorted(data["cal",30,9].items())]
    fam = np.array([r[3] for r in d])
    X = np.array([sum(r[4],[]) for r in d])
    full, route = (np.stack([r[col] for r in d]) for col in (5,6))
    base = grid.NINE.index(grid.N)
    y = full[:,[base]]-route
    for f in sorted(set(fam)):
        other = np.flatnonzero(fam!=f)
        for s in (17,42,73):
            order = np.random.default_rng(s).permutation(np.flatnonzero(fam==f))
            test = order[32:]
            assert len(test)>0
            for n in (0,4,16,32):
                tr = np.r_[other, order[:n]]
                weights = np.array([1/np.sum(fam[tr]==h) for h in fam[tr]])
                model = ExtraTreesRegressor(n_estimators=80,min_samples_leaf=8,random_state=42,n_jobs=1)
                model.fit(X[tr],y[tr],sample_weight=weights)
                yp = model.predict(X[test])
                j = yp.argmax(1)
                j[yp.max(1)<=1e-10] = base
                # 校准后固定行动基线与模型看到相同的目标家族标签。
                fixed = y[order[:n]].mean(0).argmax() if n else np.average(y[other],axis=0,weights=weights).argmax()
                gain = y[test,j]
                result.append(dict(family=f,seed=s,ncal=n,ntest=len(test),gain=gain.mean(),
                    harm=(gain < -1e-10).mean(),gain_constant=(gain-y[test,fixed]).mean()))
                for t,k in enumerate(test):
                    preds.append(dict(family=f,seed=s,ncal=n,instance=d[k][0],action=j[t],
                                      gain=gain[t],fixed_action=fixed,fixed_gain=y[k,fixed]))
    write(out/"folds.csv",result)
    write(out/"predictions.csv",preds)


if __name__=="__main__":
    grid.DESIGNS=[("cal",30,[30],grid.NINE,grid.N,5)]
    grid.run(Path(sys.argv[1]).resolve(),compare,sorted((grid.R/"expansion_20261110_budget30").glob("*/run_summary.jsonl")))
