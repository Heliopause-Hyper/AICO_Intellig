"""扩展留族重放。预算与公共算法池按覆盖预定，不读取测试成绩选池。"""
import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.experiments import run_pool9_factorial as ref

ROOT, R = ref.ROOT, ref.R
N = "SciPy:Nelder-Mead"
P = "SciPy:Powell"
TWO = [P, "Hyperopt:Random"]
NINE = [x["optimizer"]+":"+x["method"] for x in json.loads(
    (R/"balance_20261119/inverse/full/config.json").read_text())["candidates"]]
ALL = NINE + ["SciPy:COBYLA", "SciPy:SA", "Optuna:Grid", "Optuna:Random",
              "Nevergrad:CMA", "Nevergrad:DE", "Nevergrad:OnePlusOne",
              "Nevergrad:TwoPointsDE", "Hyperopt:AdaptiveTPE"]
SIXTEEN = [a for a in ALL if a not in ("SciPy:COBYLA","Optuna:Grid")]
# 名称、入组所需步数、共享同一入组样本的评估预算、完整池、探测器、前缀步数。
DESIGNS = [
    ("broad", 8, [8], TWO, P, 3),
    ("wide10", 10, [10], ALL, N, 5),
    ("wide30", 30, [30], ALL, N, 5),
    ("wide50", 50, [30,50], ALL, N, 5),
    ("long100", 100, [30,50,75,100], SIXTEEN, N, 5),
]


def pilot(out):
    out.mkdir(exist_ok=False)
    folders = ["balance_next_20261119/inverse/full","balance_20261119/heat/full",
               "advection_budget30_recovery_20261119","balance_next_20261119/thmf/full"]
    configs = [json.loads((R/f/"config.json").read_text()) for f in folders]
    # 家族轮转，固定取最前四个算例，不根据响应筛选。
    for j in range(4):
        for idx,(f,c) in enumerate(zip(folders,configs)):
            task = c["instances"][j]
            job = out/f"{j:02d}_{idx}_{task['problem_type']}"
            job.mkdir()
            cfg = {**c,"auto":False,"instances":[task],"resume":False,"seeds":[17],
                   "enable_exact_eval_cache":False,"budget":{"max_iterations":200,"time_limit_s":300},
                   "candidates":[dict(zip(("optimizer","method"),a.split(":"))) for a in ALL]}
            ref.dump(job/"config.json",cfg)
            with (job/"worker.log").open("w") as log:
                cp=subprocess.run([sys.executable,"-u","-m","scripts.generate_classification_data",
                    "--config",str(job/"config.json"),"--out_dir",str(job/"data")],cwd=ROOT,
                    stdout=log,stderr=subprocess.STDOUT)
            if cp.returncode:
                raise RuntimeError(str(job))
            from scripts.audit_expansion_health import audit
            report=audit(job/"data")
            ref.dump(job/"audit.json",report)
            print(job.name,report["runs"],report["passed"],flush=True)
            if not report["passed"] or report["runs"]!=18:
                raise RuntimeError(f"审计未通过: {job}")


def groups(rows):
    d=defaultdict(dict)
    for r in rows:
        a=r["backend_lib"]+":"+r["method"] if r["backend_lib"] and r["method"] else ""
        key=r["instance_id"],r["seed"]
        if a in ALL and (a not in d[key] or r["run_id"]<d[key][a]["run_id"]):
            d[key][a]=r
    return d


def run(out, consume=None, extra_files=()):
    out.mkdir(exist_ok=False)
    meta={r["instance_id"]:r for r in ref.rows(ref.F/"instances.jsonl")}
    files=defaultdict(list)
    for r in ref.rows(ref.F/"run_summaries.jsonl"):
        files[ROOT/r["_source_file"]].append(r)
    additions=list(extra_files)
    for batch in ["corca_balance_20261119","corca_balance_next_20261119","fast_tier_20261119"]:
        additions.extend((R/batch).glob("*/*/tasks/*/attempt_*/data/run_summary.jsonl"))
    for f in sorted(additions):
        files[f]=list(ref.rows(f))
        for m in ref.rows(f.with_name("problem_instance.jsonl")):
            meta[m["instance_id"]]=m
    data=defaultdict(dict)
    counts=Counter()
    for f,rs in sorted(files.items()):
        if not all(f.with_name(n).exists() for n in ["optimizer_run.jsonl","iteration_event.jsonl"]):
            counts["missing_file"]+=1
            continue
        # CORCA 仅用已更换接口的扩充批，不混入旧诊断记录。
        fresh="corca_balance" in str(f)
        try:
            caps={r["run_id"]:r.get("assigned_budget_eval") or 0 for r in ref.rows(f.with_name("optimizer_run.jsonl"))}
        except (json.JSONDecodeError,UnicodeError):
            counts["unreadable_run_table:"+str(f.parent.relative_to(ROOT))]+=1
            continue
        needs={}
        tasks=[]
        for (i,z),g in sorted(groups(rs).items(),key=lambda p:str(p[0])):
            m=meta.get(i,{})
            fam=m.get("template_name") or m.get("problem_type")
            if not fam or not m.get("var_upper_bound_json") or not m.get("var_lower_bound_json"):
                continue
            if fam in ("default","burnup","xenon","state") and not fresh:
                continue
            if fresh:
                fam=next(x for x in ("state","burnup","xenon") if x in f.parts)
            for name,l,bs,alg,probe,k in DESIGNS:
                if i in data[name,bs[0],len(alg)] or not all(
                    a in g and min(g[a]["num_evals"] or 0,caps.get(g[a]["run_id"],0))>=l for a in alg):
                    continue
                ids=[g[a]["run_id"] for a in alg]
                for a,rid in zip(alg,ids):
                    n,pk=needs.get(rid,(0,0))
                    needs[rid]=max(n,l),max(pk,k if a==probe else 0)
                tasks.append((i,z,fam,m,name,l,bs,alg,probe,k,ids))
        if not tasks:
            continue
        v=defaultdict(dict)
        prefixes=defaultdict(dict)
        try:
            for e in ref.rows(f.with_name("iteration_event.jsonl")):
                rid=e["run_id"]
                if rid in needs and 1<=e["eval_index"]<=needs[rid][0]:
                    t=e["eval_index"]
                    if t in v[rid]:
                        raise ValueError((f,rid,t))
                    v[rid][t]=ref.score(e)
                    if t<=needs[rid][1]:
                        prefixes[rid][t]=e
        except (ValueError,UnicodeError):
            counts["unreadable_events:"+str(f.parent.relative_to(ROOT))]+=1
            continue
        for i,z,fam,m,name,l,bs,alg,probe,k,ids in tasks:
            if i in data[name,bs[0],len(alg)]:
                continue
            if not all(all(t in v[r] for t in range(1,l+1)) for r in ids):
                counts["missing_steps"]+=1
                continue
            base=alg.index(probe)
            fs=ref.features(m,[prefixes[ids[base]][t] for t in range(1,k+1)])
            arr=np.array([[v[r][t] for t in range(1,l+1)] for r in ids])
            for b in bs:
                full=arr[:,:b].min(1)
                route=np.minimum(arr[base,:k].min(),arr[:,:b-k].min(1))
                route[base]=full[base]
                for pool in ([alg,NINE] if len(alg)>9 else [alg]):
                    js=[alg.index(a) for a in pool]
                    data[name,b,len(pool)][i]=(i,str(f.relative_to(ROOT)),z,fam,fs,full[js],route[js])
    ref.dump(out/"protocol.json",{"designs":DESIGNS,"pool9":NINE,"skips":counts,
        "rule":"每个算例每个设计取按源路径排序的首个完整共同种子；实际与名义预算均须足够。"})
    if consume is not None:
        return consume(out,data)
    metrics=[]
    for (name,b,p),byid in sorted(data.items()):
        d=list(byid.values())
        if len({x[3] for x in d})<2:
            continue
        pool=next(a for n,_,__,a,___,____ in DESIGNS if n==name)
        base=(NINE if p==9 else pool).index(P if p==2 else N)
        pred=ref.evaluate(d,base)
        key=f"{name}_B{b}_P{p}"
        with (out/(key+".csv")).open("w") as h:
            w=csv.DictWriter(h,fieldnames=pred[0]);w.writeheader();w.writerows(pred)
        for fam in sorted({r["family"] for r in pred}):
            rr=[r for r in pred if r["family"]==fam]
            for g in ref.GROUPS:
                gain=np.array([r["default_loss"]-r[g] for r in rr])
                metrics.append(dict(design=name,budget=b,pool=p,family=fam,n=len(rr),group=g,
                    gain=gain.mean(),harm=(gain< -1e-10).mean(),
                    gain_fixed=np.mean([r["fixed_loss"]-r[g] for r in rr])))
        print(key,len(d),flush=True)
    with (out/"family_metrics.csv").open("w") as h:
        w=csv.DictWriter(h,fieldnames=metrics[0]);w.writeheader();w.writerows(metrics)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["pilot","replay","short"])
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    if args.mode=="short":
        DESIGNS=[("all_family_short",4,[4],TWO,P,2)]
    (pilot if args.mode=="pilot" else run)(args.out.resolve())
