"""同一家族中独立完整运行的领先频率与固定算法损失。"""
import sys
from pathlib import Path
import numpy as np
from scripts.experiments.scale_lofo import grid, write


def summarize(out, data):
    stats, detail = [], []
    for (name,b,p), group in sorted(data.items()):
        pool=grid.ALL if p==18 else grid.NINE
        for fam in sorted({r[3] for r in group.values()}):
            vals=np.stack([r[5] for r in group.values() if r[3]==fam])
            eligible=vals.min(1)<1.
            v=vals[eligible]
            if not len(v):
                continue
            gap=v-v.min(axis=1,keepdims=True)
            top=gap<=1e-10
            unique=top.sum(1)==1
            hits=top.sum(0)
            mode=min(range(p),key=lambda j:(-hits[j],gap[:,j].mean()))
            fixed=v.mean(0).argmin()
            stats.append(dict(cohort=name,pool=p,family=fam,n=len(vals),eligible=len(v),
                mode=pool[mode],top=int(hits[mode]),unique=int((top[:,mode]&unique).sum()),
                ties=int((~unique).sum()),all_tie=int(top.all(1).sum()),
                fixed=pool[fixed],fixed_top=int(hits[fixed]),mean_gap=gap[:,fixed].mean()))
            for j,a in enumerate(pool):
                detail.append(dict(cohort=name,pool=p,family=fam,algorithm=a,n=len(v),
                    top=int(hits[j]),unique=int((top[:,j]&unique).sum()),mean_gap=gap[:,j].mean()))
    write(out/"summary.csv",stats)
    write(out/"algorithms.csv",detail)


if __name__=="__main__":
    grid.DESIGNS=[("main",30,[30],grid.NINE,grid.N,5),("matched",30,[30],grid.ALL,grid.N,5)]
    grid.run(Path(sys.argv[1]).resolve(),summarize,
             sorted((grid.R/"expansion_20261110_budget30").glob("*/run_summary.jsonl")))
