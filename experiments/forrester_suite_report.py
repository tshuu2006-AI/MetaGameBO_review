"""Per-seed statistics and matched-protocol figures; no training or policy changes."""
import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from experiments.forrester_robust import write_json
from experiments.common import _atomic_write
from experiments.forrester_suite_config import VARIANTS, LABELS, identity,same_episode,expected_episode
from models.base import cvar
from models.metrics import empirical_cvar


def add_history(r):
    """Keep original training logs; expose the final post-update evaluation explicitly."""
    log=r["training"];history=[]
    missing=r["episode"].get("missing_validation_tasks",[])
    if missing:
        if r["config"]["protocol"]!="historical":raise ValueError("controlled protocol requires validation for every task")
        # Null records absence of validation observations, not an imputed loss.
        for index in missing:
            if log["final"]["val_task_losses"][index] is None or np.isnan(log["final"]["val_task_losses"][index]):
                log["final"]["val_task_losses"][index]=None
        r["evaluation_note"]=f"Exact historical split: {len(missing)} tasks have no validation rows; historical nanmean/CVaR exclude them. IDs: {missing}"
    for i,it in enumerate(log["iteration"]):
        d=dict(log["diagnostics"][i])
        d.update(iteration=it,train_avg=log["avg_task_loss"][i],train_cvar=log["cvar_task_loss"][i],
                 held_out_avg=log["val_avg_task_loss"][i],held_out_cvar=log["val_cvar_task_loss"][i],
                 adaptive_ess_active=d.get("effective_temperature") is not None and d.get("scheduled_temperature") is not None
                   and d["effective_temperature"]>d["scheduled_temperature"]+1e-6)
        history.append(d)
    last=dict(history[-1]);f=log["final"]
    last.update(iteration=r["completed_iterations"],weight_iteration=history[-1]["iteration"],
        train_avg=f["train_avg"],train_cvar=f["train_cvar"],held_out_avg=f["val_avg"],held_out_cvar=f["val_cvar"],
        note="Post-update classifier evaluation; weights are the policy used in the last gradient step.")
    history.append(last);r["history"]=history
    return r


def validate_record(r,c,seed):
    try:
        if r["status"]!="success" or r["config"]!=c or r["seed"]!=seed or r["completed_iterations"]!=c["iters"]:
            return False
        expected=expected_episode(json.dumps(c,sort_keys=True),seed)
        if not same_episode(r["episode"],expected):return False
        if r["episode"].get("missing_validation_tasks",[])!=expected["missing_validation_tasks"]:return False
        log=r["training"]; f=log["final"]
        if log["iteration"][-1]!=c["iters"]-1 or len(log["diagnostics"])!=len(log["iteration"]):
            return False
        required=list(range(0,c["iters"],c["log_every"]))
        if required[-1]!=c["iters"]-1: required.append(c["iters"]-1)
        if log["iteration"]!=required: return False
        for k in ("avg_task_loss","cvar_task_loss","val_avg_task_loss","val_cvar_task_loss"):
            if len(log[k])!=len(required) or not np.isfinite(log[k]).all(): return False
        for k in ("train_avg","train_cvar","val_avg","val_cvar"):
            if not np.isfinite(f[k]): return False
        val=np.asarray(f["val_task_losses"],dtype=float)
        missing=r["episode"].get("missing_validation_tasks",[])
        if val.shape!=(c["n_tasks"],): return False
        if missing and c["protocol"]!="historical":return False
        present=np.ones(c["n_tasks"],dtype=bool);present[missing]=False
        if not np.isfinite(val[present]).all() or (missing and not np.isnan(val[missing]).all()): return False
        val=val[present]
        risk=empirical_cvar if c["protocol"]=="controlled" else cvar
        if not np.isclose(val.mean(),f["val_avg"],rtol=1e-10) or not np.isclose(risk(val,c["alpha"]),f["val_cvar"],rtol=1e-10): return False
        for d in log["diagnostics"]:
            p=np.asarray(d["task_weights"])
            if p.shape!=(c["n_tasks"],) or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1.): return False
        return np.isfinite(r["runtime_seconds"]) and all(k in r["episode"] for k in ("data_sha256","split_sha256","initialization_sha256"))
    except (KeyError,IndexError,TypeError,ValueError):
        return False


def result_path(root,variant,seed):
    return root/VARIANTS[variant]/f"seed{seed}.json"


def mean_se(values):
    v=np.asarray(values,dtype=float)
    return (float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else None) if len(v) else (None,None)


def formatted(mean,se):
    return "—" if mean is None else f"{mean:.4f} ± {se:.5f}" if se is not None else f"{mean:.4f} (SE unavailable; n=1)"


def save_csv(path, rows):
    if not rows: return
    out=io.StringIO(); w=csv.DictWriter(out,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    _atomic_write(path,out.getvalue().encode())


def report(root,configs,seeds,figures=True):
    root=Path(root); folder=root/"summary";folder.mkdir(parents=True,exist_ok=True)
    records={};statuses={}; per_seed=[];aggregated=[];paired=[]
    for variant,c in configs.items():
        statuses[variant]={"successful":[],"failed":[],"incomplete":[],"invalid":[]}
        for seed in seeds:
            path=result_path(root,variant,seed)
            try:r=json.loads(path.read_text()) if path.exists() else {}
            except (OSError,ValueError):r={"status":"invalid"}
            if validate_record(r,c,seed):
                statuses[variant]["successful"].append(seed);records[(variant,seed)]=r
                f=r["training"]["final"];d=r["training"]["diagnostics"][-1]
                ds=r["training"]["diagnostics"]
                active=sum(x.get("effective_temperature") is not None and x.get("scheduled_temperature") is not None
                           and x["effective_temperature"]>x["scheduled_temperature"]+1e-6 for x in ds)
                per_seed.append(dict(variant=variant,seed=seed,protocol=c["protocol"],train_avg=f["train_avg"],train_cvar=f["train_cvar"],
                    held_out_avg=f["val_avg"],held_out_cvar=f["val_cvar"],ess=d["ess"],normalized_ess=d["normalized_ess"],
                    entropy=d["entropy"],max_weight=d["max_weight"],min_weight=d["min_weight"],
                    runtime=r["runtime_seconds"],local_model_time=f.get("local_model_time"),
                    ess_activation_logged_fraction=active/len(ds),origin=r.get("provenance",{}).get("kind","native")))
                per_seed[-1]["validation_task_count"]=c["n_tasks"]-len(r["episode"].get("missing_validation_tasks",[]))
            else:
                status="failed" if r.get("status")=="failed" else "invalid" if r.get("status") in ("success","invalid") else "incomplete"
                statuses[variant][status].append(seed)
        rs=[r for r in per_seed if r["variant"]==variant]
        a=dict(variant=variant,seeds=len(rs),expected=len(seeds),failed=len(statuses[variant]["failed"]),
               incomplete=len(statuses[variant]["incomplete"]),invalid=len(statuses[variant]["invalid"]))
        for metric in ("train_avg","train_cvar","held_out_avg","held_out_cvar","ess","normalized_ess","entropy","max_weight","min_weight","runtime","ess_activation_logged_fraction"):
            a[metric+"_mean"],a[metric+"_se"]=mean_se([r[metric] for r in rs])
        aggregated.append(a)
    for variant in configs:
        if variant=="A":continue
        matches=[s for s in seeds if ("A",s) in records and (variant,s) in records]
        for metric in ("val_avg","val_cvar"):
            # Reject paired data if the observed datasets/splits/initialization differ.
            compatible=[s for s in matches if same_episode(records[(variant,s)]["episode"],records[("A",s)]["episode"])]
            baseline=np.array([records[("A",s)]["training"]["final"][metric] for s in compatible])
            proposed=np.array([records[(variant,s)]["training"]["final"][metric] for s in compatible])
            diff=proposed-baseline;m,se=mean_se(diff)
            radius=float(student_t.ppf(.975,len(diff)-1)*se) if len(diff)>1 else None
            paired.append(dict(variant=variant,metric=metric,paired_n=len(diff),incompatible_pairs=len(matches)-len(compatible),
                mean_paired_difference=m,se_paired_difference=se,ci95_low=m-radius if radius is not None else None,
                ci95_high=m+radius if radius is not None else None,
                improvement_percent=100*(baseline.mean()-proposed.mean())/baseline.mean() if len(diff) and baseline.mean()!=0 else None,
                wins=int((diff < -1e-12).sum()),losses=int((diff>1e-12).sum()),ties=int((np.abs(diff)<=1e-12).sum())))
    write_json(folder/"experiment_status.json",dict(expected_seeds=seeds,protocol=next(iter(configs.values()))["protocol"],status=statuses))
    write_json(folder/"experiment_config.json",dict(configurations=configs,seeds=seeds,primary="final held-out weighted BCE",paired=paired))
    save_csv(folder/"forrester_metagamebo_summary.csv",aggregated)
    save_csv(folder/"forrester_metagamebo_per_seed.csv",per_seed)
    save_csv(folder/"forrester_metagamebo_paired.csv",paired)
    lines=["# Forrester: MetaGameBO benchmark", "", f"Protocol: {next(iter(configs.values()))['protocol']}. Final classifier weighted BCE; not target BO regret.", "",
           "| Algorithm | Seeds | Train Avg Loss | Train CVaR0.8 | Held-out Avg Loss | Held-out CVaR0.8 |", "|---|---|---|---|---|---|"]
    stability=["# Stability and completion", "", "| Algorithm | ESS | nESS | Entropy | Max weight | Min weight | Runtime (s) | Failed / incomplete / invalid |", "|---|---|---|---|---|---|---|---|"]
    for a in aggregated:
        cells=[formatted(a[k+"_mean"],a[k+"_se"]) for k in ("train_avg","train_cvar","held_out_avg","held_out_cvar")]
        lines.append(f"| {LABELS[a['variant']]} | {a['seeds']}/{a['expected']} | "+" | ".join(cells)+" |")
        cells=[formatted(a[k+"_mean"],a[k+"_se"]) for k in ("ess","normalized_ess","entropy","max_weight","min_weight","runtime")]
        stability.append(f"| {LABELS[a['variant']]} | "+" | ".join(cells)+f" | {a['failed']} / {a['incomplete']} / {a['invalid']} |")
    lines += ["", "SE uses sample standard deviation / sqrt(successful seeds). Missing and failed seeds are not substituted.",
              "Only same-protocol results are aggregated. Runtime includes actual cache state; cold and warm local-fit timings are not equivalent."]
    notes=sorted({r["evaluation_note"] for r in records.values() if r.get("evaluation_note")})
    lines += ["",*notes]
    comparison=["# Direct comparison versus same-protocol A", "", "Loss columns use all successful seeds; improvement and wins use only compatible paired seeds. Positive improvement means lower proposed loss.", "",
                "| Algorithm | Avg Loss | CVaR0.8 | Avg Improvement (%) | CVaR Improvement (%) | Win Seeds (Avg / CVaR) |",
                "|---|---|---|---|---|---|"]
    for a in aggregated:
        v=a["variant"];pm={p["metric"]:p for p in paired if p["variant"]==v}
        def improvement(metric):
            value=pm.get(metric,{}).get("improvement_percent")
            return f"{value:.2f}" if value is not None else "—"
        def wins(metric):
            p=pm.get(metric,{})
            return f"{p.get('wins',0)}/{p.get('paired_n',0)}" if p else "—"
        comparison.append(f"| {LABELS[v]} | {formatted(a['held_out_avg_mean'],a['held_out_avg_se'])} | {formatted(a['held_out_cvar_mean'],a['held_out_cvar_se'])} | {improvement('val_avg')} | {improvement('val_cvar')} | {wins('val_avg')} / {wins('val_cvar')} |")
    comparison += ["", "## Paired details", "", "Difference = proposed minus baseline. CI: two-sided Student-t 95%, descriptive (no multiplicity adjustment).", "",
        "| Algorithm | Metric | Paired seeds | Difference | Improvement (%) | Wins / losses / ties | 95% CI |", "|---|---|---|---|---|---|---|"]
    for p in paired:
        comparison.append(f"| {LABELS[p['variant']]} | {p['metric']} | {p['paired_n']} | {p['mean_paired_difference']} | {p['improvement_percent']} | {p['wins']} / {p['losses']} / {p['ties']} | [{p['ci95_low']}, {p['ci95_high']}] |")
    for name,content in (("forrester_metagamebo_benchmark.md",lines),("forrester_metagamebo_comparison.md",comparison),("forrester_metagamebo_stability.md",stability)):
        _atomic_write(folder/name,("\n".join(content)+"\n").encode())
    if figures:plot(folder,configs,seeds,records)
    return statuses


def plot(folder,configs,seeds,records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors=dict(zip(VARIANTS,("#222222","#0072B2","#D55E00","#009E73","#CC79A7","#E69F00")))
    styles={v:("--" if v in ("E","C") else "-") for v in VARIANTS}
    def draw(ax,variant,xs,ys,label=None):
        if not ys:return
        y=np.stack(ys);m=y.mean(0);se=y.std(0,ddof=1)/np.sqrt(len(y)) if len(y)>1 else np.zeros_like(m)
        ax.plot(xs,m,label=label or f"{LABELS[variant]} (n={len(y)})",color=colors[variant],ls=styles[variant])
        if len(y)>1: ax.fill_between(xs,m-se,m+se,alpha=.15,color=colors[variant])
    fig,axes=plt.subplots(1,4,figsize=(20,4.5))
    keys=[("avg_task_loss","train_avg","Train: avg task loss"),("cvar_task_loss","train_cvar","Train: CVaR0.8 of task loss"),
          ("val_avg_task_loss","val_avg","Held-out: avg task loss"),("val_cvar_task_loss","val_cvar","Held-out: CVaR0.8 of task loss")]
    counts=[]
    grid=np.linspace(0,1,101)
    for v,c in configs.items():
        rs=[records[(v,s)] for s in seeds if (v,s) in records];counts.append(len(rs))
        for ax,(key,final,title) in zip(axes,keys):
            ys=[]
            for r in rs:
                log=r["training"];x=np.r_[log["iteration"],c["iters"]]/c["iters"]
                ys.append(np.interp(grid,x,log[key]+[log["final"][final]]))
            draw(ax,v,grid,ys)
    for ax,(_,_,title) in zip(axes,keys):
        ax.set(title=title,xlabel="Training progress",ylabel="Weighted BCE");ax.grid(alpha=.25)
    if records: axes[0].legend(fontsize=7)
    suffix="mean ± s.e. over 10 seeds" if counts and all(n==10 for n in counts) else "incomplete: "+", ".join(f"{v} n={n}/{len(seeds)}" for v,n in zip(configs,counts))
    fig.suptitle(("PILOT — " if any(c["pilot"] for c in configs.values()) else "")+"Forrester: MetaGameBO meta-training curves ("+suffix+")")
    fig.tight_layout()
    for ext in ("png","pdf"):fig.savefig(folder/f"forrester_metagamebo_training_curves.{ext}",dpi=160)
    plt.close(fig)
    for name,key,title in (("ess","ess","Effective Sample Size"),("entropy","entropy","Task entropy"),("max_weight","max_weight","Maximum task weight"),("temperature","effective_temperature","Scheduled versus effective temperature"),("ess_activation","activation","Adaptive ESS activation (logged steps)")):
        fig,ax=plt.subplots(figsize=(9,4))
        for v,c in configs.items():
            rs=[records[(v,s)] for s in seeds if (v,s) in records]
            ys=[];scheduled=[]
            for r in rs:
                ds=r["training"]["diagnostics"];x=np.array([d["iteration"] for d in ds])/max(1,c["iters"]-1)
                if key in ("effective_temperature","activation") and not any(d.get("scheduled_temperature") is not None for d in ds):continue
                vals=[float(d["effective_temperature"]>d["scheduled_temperature"]+1e-6) if key=="activation" else d[key] for d in ds]
                ys.append(np.interp(grid,x,vals))
                if key=="effective_temperature":scheduled.append(np.interp(grid,x,[d["scheduled_temperature"] for d in ds]))
            draw(ax,v,grid,ys)
            if scheduled:ax.plot(grid,np.stack(scheduled).mean(0),color=colors[v],ls=":",label=f"{v} scheduled")
        ax.set(xlabel="Training progress",ylabel=title,title=title);ax.grid(alpha=.25)
        if ax.lines:ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(folder/f"forrester_metagamebo_{name}.png",dpi=160);plt.close(fig)
