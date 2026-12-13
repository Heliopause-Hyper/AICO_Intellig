"""九算法固定预算、跨家族的离线独立重启对照。"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
F = R / "curated_datasets"
K = 5
GROUPS = ("none", "A", "B", "C", "AB", "AC", "BC", "ABC")


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def finite(x):
    return x is not None and math.isfinite(float(x))


def features(meta, events):
    widths = np.array(meta["var_upper_bound_json"]) - np.array(meta["var_lower_bound_json"])
    a = [len(widths), meta.get("num_constraints") or 0, widths.mean(), widths.max(),
         float(meta.get("objective_type") == "max")]
    ys = [e["objective_raw"] for e in events]
    # 缺失值用固定常数代替，并同时给出缺失标志；不读未来轨迹。
    b = [float(y) if finite(y) else 0 for y in ys] + [int(not finite(y)) for y in ys]
    x = np.asarray([e["x_json"] for e in events], dtype=float)
    c = list(np.linalg.norm(np.diff(x, axis=0), axis=1)) + [
        len(np.unique(x, axis=0)), sum(bool(e["feasible_flag"]) for e in events)]
    c += [e.get("constraint_violation_total") or 0 for e in events]
    return [np.nan_to_num(t, nan=0., posinf=1e8, neginf=-1e8).tolist() for t in [a,b,c]]


def score(e):
    v = e["loss_value"]
    if e["solver_status"] != "ok" or not e["feasible_flag"] or not finite(v):
        return 1.
    return .5 + math.atan(float(v))/math.pi


def prepare(out):
    conf = json.loads((R/"balance_20261119/inverse/full/config.json").read_text())
    alg = [(a["optimizer"], a["method"]) for a in conf["candidates"]]
    base = alg.index(("SciPy", "Nelder-Mead"))
    meta = {r["instance_id"]: r for r in rows(F/"instances.jsonl")}
    groups = defaultdict(dict)
    for r in rows(F/"run_summaries.jsonl"):
        a = (r["backend_lib"], r["method"])
        if a not in alg or (r["num_evals"] or 0) < 30 or r["seed"] is None:
            continue
        key = (r["instance_id"], r["_source_experiment"], r["seed"])
        v = (r["run_id"], r["num_evals"], str(Path(r["_source_file"]).with_name("iteration_event.jsonl")))
        j = alg.index(a)
        if j not in groups[key] or v[0] < groups[key][j][0]:
            groups[key][j] = v
    tasks = []
    ids = defaultdict(dict)
    invalid = Counter()
    for tier, length, seeds in [("main",30,3), ("long",100,1)]:
        byid = defaultdict(lambda: defaultdict(list))
        for (i,s,z), g in groups.items():
            if len(g)==9 and min(v[1] for v in g.values()) >= length:
                byid[i][s].append(z)
        for i, batches in sorted(byid.items()):
            possible = sorted(s for s,z in batches.items() if len(z)>=seeds)
            if not possible:
                continue
            m = meta.get(i,{})
            fam = m.get("template_name") or m.get("problem_type")
            if not fam or not m.get("var_upper_bound_json") or not m.get("var_lower_bound_json"):
                invalid[tier+":no_metadata"]+=1
                continue
            s = possible[0]
            zs = sorted(batches[s])[:seeds]
            task = []
            for z in zs:
                ordered = [groups[i,s,z][j] for j in range(9)]
                task.append((z,[v[0] for v in ordered]))
                for j,(rid,n,p) in enumerate(ordered):
                    ids[p][rid] = (max(length,ids[p].get(rid,(0,False))[0]),j==base)
            tasks.append((tier,i,s,fam,task))
    data = {}
    for p,wanted in sorted(ids.items()):
        path=ROOT/p
        if not path.exists():
            invalid["missing_event_files"]+=1
            continue
        print("读取",p,len(wanted),flush=True)
        for e in rows(path):
            rid=e["run_id"]
            if rid not in wanted:
                continue
            n,probe=wanted[rid]
            k=e["eval_index"]
            if not 1<=k<=n:
                continue
            vals, prefix=data.setdefault(rid,({},{}))
            if k in vals:
                raise ValueError((rid,k))
            vals[k]=score(e)
            if probe and k<=K:
                prefix[k]=e
    datasets=defaultdict(list)
    for tier,i,s,fam,task in tasks:
        budgets=[30] if tier=="main" else [30,50,100]
        if any(len(data.get(r,({},))[0])<max(budgets) for _,rs in task for r in rs):
            invalid[tier+":incomplete_events"]+=1
            continue
        for z,rs in task:
            fs=features(meta[i],[data[rs[base]][1][k] for k in range(1,K+1)])
            for b in budgets:
                vals=np.array([[data[r][0][k] for k in range(1,b+1)] for r in rs])
                full=vals.min(1)
                route=np.minimum(vals[base,:K].min(),vals[:,:b-K].min(1))
                route[base]=full[base]
                datasets[tier,b].append((i,s,z,fam,fs,full,route))
    dump(out/"audit.json",{"pool":alg,"default":base,"exclusions":invalid,
        "counts":{str(k):dict(Counter(v[3] for v in d)) for k,d in datasets.items()}})
    return datasets,base


def evaluate(d,base):
    fam=np.array([r[3] for r in d])
    inst=np.array([r[0] for r in d])
    full=np.array([r[5] for r in d])
    route=np.array([r[6] for r in d])
    target=route[:,[base]]-route
    preds=[]
    for f in sorted(set(fam)):
        tr,te=fam!=f,fam==f
        w=np.array([1/sum(fam[tr]==ff) for ff in fam[tr]])
        fixed=int(np.average(full[tr],axis=0,weights=w).argmin())
        common=int(np.average(route[tr],axis=0,weights=w).argmin())
        decisions={}
        for g in GROUPS:
            if g=="none":
                decisions[g]=np.full(te.sum(),common)
                continue
            X=np.array([sum((v for l,v in zip("ABC",r[4]) if l in g),[]) for r in d])
            model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=8,random_state=42,n_jobs=1)
            model.fit(X[tr],target[tr],sample_weight=w)
            y=model.predict(X[te])
            dec=y.argmax(1)
            dec[y.max(1)<=1e-10]=base
            decisions[g]=dec
        for t,k in enumerate(np.flatnonzero(te)):
            row={"family":f,"instance":inst[k],"source":d[k][1],"seed":d[k][2],
                 "default_loss":full[k,base],"fixed_loss":full[k,fixed],"fixed_alg":fixed}
            for g in GROUPS:
                j=int(decisions[g][t])
                row[g]=route[k,j]
                row[g+"_alg"]=j
            preds.append(row)
    return preds


def main(out):
    out.mkdir(exist_ok=False)
    datasets,base=prepare(out)
    stats={}
    for (tier,b),d in datasets.items():
        preds=evaluate(d,base)
        key=f"{tier}_{b}"
        with (out/(key+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=preds[0]); w.writeheader(); w.writerows(preds)
        stats[key]={}
        for fam in sorted({r["family"] for r in preds}):
            rr=[r for r in preds if r["family"]==fam]
            stats[key][fam]={g:{"gain_default":np.mean([r["default_loss"]-r[g] for r in rr]),
                                 "gain_fixed":np.mean([r["fixed_loss"]-r[g] for r in rr]),
                                 "harm_default":np.mean([r[g]>r["default_loss"]+1e-10 for r in rr])} for g in GROUPS}
        stats[key]["macro"]={g:{m:np.mean([v[g][m] for v in stats[key].values()])
                                  for m in ("gain_default","gain_fixed","harm_default")} for g in GROUPS}
        dump(out/"metrics.json",stats)
        print(key,len(d),stats[key]["macro"]["ABC"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)
