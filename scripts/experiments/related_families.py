"""固定训练量的家族替换实验：历史六模板和受控简化物理模型。"""
import gzip
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor
from scripts.experiments.scale_lofo import grid, write


def assess(d, training, test, base):
    x, y = d
    model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=8,random_state=42,n_jobs=1)
    model.fit(x[training], y[training])
    q=model.predict(x[test])
    action=q.argmax(1)
    action[q.max(1)<=1e-10]=base
    gain=y[test,action]
    return gain.mean(), (gain < -1e-10).mean()


def inputs(rows, base):
    return (np.array([sum(r[4],[]) for r in rows]),
            np.array([r[5][base]-r[6] for r in rows]))


def historical(out,data):
    rows=[v for _,v in sorted(data["historic",30,9].items())]
    fam=np.array([r[3] for r in rows])
    base=grid.NINE.index(grid.N)
    d=inputs(rows,base)
    res=[]
    for t in sorted(set(fam)):
        test=np.flatnonzero(fam==t)
        for donor in sorted(set(fam)-{t}):
            for seed in (17,42,73,91,103):
                rng=np.random.default_rng(seed)
                order={f:rng.permutation(np.flatnonzero(fam==f)) for f in sorted(set(fam))}
                anchors=sorted(set(fam)-{t,donor})
                common=np.concatenate([order[f][:32] for f in anchors])
                extra=np.concatenate([order[f][32:40] for f in anchors])
                for arm,more in [("old",extra),("donor",order[donor][:32])]:
                    tr=np.r_[common,more]
                    assert len(set(tr))==160 and not np.intersect1d(tr,test).size
                    g,h=assess(d,tr,test,base)
                    res.append(dict(target=t,donor=donor,seed=seed,arm=arm,ntrain=len(tr),ntest=len(test),gain=g,harm=h))
    write(out/"historical.csv",res)


FAMS=("flow_inverse","flow_design","heat_inverse","heat_design")


def objective(f,u,a,b,w):
    x,y=.5+1.5*np.asarray(u)
    if f=="flow_inverse":
        # 两个串联管段；在两个测压位置反演半径，压降与 r^-4 成正比。
        p1=(a/x)**4-1
        p2=((1/x**4+w/y**4)/(1/a**4+w/b**4))-1
        return float((p1*p1+p2*p2)/2)
    if f=="heat_inverse":
        # 单热容阶跃响应；由三个温度观测反演热阻与热容。
        t=np.array([.25,1.,3.])*w
        obs=a*(-np.expm1(-t/(a*b)))
        return float(np.mean(((x*(-np.expm1(-t/(x*y)))-obs)/a)**2))
    if f=="flow_design":
        # 两个串联管段的压损与材料用量折中。
        return float((a/x**4+b/y**4+w*(x*x+y*y))/6)
    # 平板隔热层的厚度和换热面积：热泄漏、材料与面积的成本折中。
    return float((a*y/(x+b)+w*x*y+.25/y)/3)


def synthetic(out):
    rows=[]
    with gzip.open(out/"reduced_traces.jsonl.gz","wt") as log:
        for fi,f in enumerate(FAMS):
            for i in range(96):
                rng=np.random.default_rng(13000+fi*1000+i)
                a,b,w=rng.uniform(.65,1.85,3)
                if f.endswith("inverse"):
                    assert objective(f,(np.array([a,b])-.5)/1.5,a,b,w)<1e-20
                start=rng.uniform(.15,.85,2)
                traces=[]
                for action in ("Nelder-Mead","Powell","Random"):
                    tr=[]
                    def fun(u):
                        val=objective(f,u,a,b,w)
                        tr.append((np.asarray(u).tolist(),val))
                        return val
                    if action=="Random":
                        for u in rng.uniform(0,1,(30,2)):
                            fun(u)
                    else:
                        minimize(fun,start,bounds=[(0,1)]*2,method=action,options={"maxfev":30})
                    assert 5<=len(tr)<=30 and all(np.isfinite(v) for _,v in tr)
                    traces.append(tr)
                log.write(json.dumps(dict(family=f,instance=i,parameters=[a,b,w],traces=traces))+"\n")
                prefix=traces[0][:5]
                fs=grid.ref.features(dict(var_lower_bound_json=[0,0],var_upper_bound_json=[1,1]),
                    [dict(objective_raw=v,x_json=x,feasible_flag=True) for x,v in prefix])
                def best(tr):
                    return .5+np.arctan(min(v for _,v in tr))/np.pi
                full=np.array([best(tr) for tr in traces])
                route=np.array([full[0]]+[min(best(prefix),best(tr[:25])) for tr in traces[1:]])
                rows.append((i,None,None,f,fs,full,route))
    fam=np.array([r[3] for r in rows])
    d=inputs(rows,0)
    res=[]
    for t in FAMS:
        phys,task=t.split("_")
        other=next(f for f in FAMS if not f.startswith(phys) and not f.endswith(task))
        same_phys=next(f for f in FAMS if f!=t and f.startswith(phys))
        same_task=next(f for f in FAMS if f!=t and f.endswith(task))
        test=np.flatnonzero(fam==t)
        for s in (17,42,73,91,103):
            rng=np.random.default_rng(s)
            order={f:rng.permutation(np.flatnonzero(fam==f)) for f in FAMS}
            for arm,donor,more in [("old",other,order[other][32:64]),
                                   ("physics",same_phys,order[same_phys][:32]),
                                   ("task",same_task,order[same_task][:32])]:
                tr=np.r_[order[other][:32],more]
                assert len(set(tr))==64 and not np.intersect1d(tr,test).size
                g,h=assess(d,tr,test,0)
                res.append(dict(target=t,anchor=other,donor=donor,seed=s,arm=arm,ntrain=64,ntest=len(test),gain=g,harm=h))
    write(out/"controlled.csv",res)


if __name__=="__main__":
    out=Path(sys.argv[1]).resolve()
    grid.DESIGNS=[("historic",30,[30],grid.NINE,grid.N,5)]
    grid.run(out,historical,sorted((grid.R/"expansion_20261110_budget30").glob("*/run_summary.jsonl")))
    synthetic(out)
