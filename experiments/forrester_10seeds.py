"""Frozen Forrester 10-seed MetaGameBO comparison. No new algorithm or tuning."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import signal
import time
import traceback

import numpy as np
import torch

from benchmarks.forrester import BOUNDS,make_meta_tasks
from experiments.forrester_robust import write_json
from experiments.forrester_suite_config import (VARIANTS,configuration,identity,train_config,game_config,episode_metadata,same_episode)
from experiments.forrester_suite_import import inventory_and_import
from experiments.forrester_suite_report import report,result_path,validate_record,add_history
from models.malibo.training import meta_train,prepare_episode_data
from models.malibo.runtime import fingerprint,atomic_torch_save,TrainingInterrupted
from models.metagamebo_remake.model import MetaGameBORemake


def parser():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol",choices=["controlled","historical","both"],default="controlled")
    ap.add_argument("--variants",nargs="+",choices=list(VARIANTS),default=["A","E","I20","I21"])
    ap.add_argument("--seeds",type=int,default=10,help="planned seeds 0..N-1; default 0..9")
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--seed-values",nargs="+",type=int,help="execute this subset of planned seeds")
    group.add_argument("--seed-range",nargs=2,type=int,metavar=("START","STOP"),help="execute START <= seed < STOP")
    ap.add_argument("--output",type=Path,default=Path("/kaggle/working/results/metagamebo_forrester_10seeds") if Path("/kaggle/working").exists() else Path("results/metagamebo_forrester_10seeds"))
    ap.add_argument("--import-archive",nargs="+",type=Path,default=[])
    ap.add_argument("--resume",type=Path,help="previous output ROOT of this suite, copied without replacing existing files")
    ap.add_argument("--hours",type=float,default=11.,help="soft budget; reserve 60s for final report")
    ap.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    ap.add_argument("--checkpoint-seconds",type=float,default=60.)
    ap.add_argument("--report-only",action="store_true")
    ap.add_argument("--audit-only",action="store_true")
    ap.add_argument("--pilot",action="store_true",help="tiny separate configuration; never a main result")
    return ap


def copy_missing(source,destination):
    for path in source.rglob("*"):
        if path.is_file():
            dest=destination/path.relative_to(source)
            if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)


def prime_baseline_cache(root,c,seed,tasks,cfg,episode):
    """Migrate verified JSON baseline constants, never load archived pickle files."""
    if c["leader"]=="cvar_kde" or c["policy"]["score_mode"]=="raw_loss":return 0
    target_device="cuda" if cfg.device=="auto" and torch.cuda.is_available() else "cpu" if cfg.device=="auto" else cfg.device
    for variant in VARIANTS:
        path=result_path(root,variant,seed)
        if not path.exists():continue
        try:
            r=json.loads(path.read_text());other=r["config"]
            if not validate_record(r,other,seed) or not same_episode(r["episode"],episode):continue
            if any(other[k]!=c[k] for k in c if k not in ("variant","leader","policy")):continue
            f=r["training"]["final"]
            if f.get("device")!=target_device:continue
            values,steps,converged=f["local_losses"],f["local_fit_steps"],f["local_converged"]
            if not len(values)==len(steps)==len(converged)==c["n_tasks"] or not np.isfinite(values).all():continue
            key=fingerprint(prepare_episode_data(tasks,cfg,True),cfg)
            count=0
            for i,(loss,n,conv) in enumerate(zip(values,steps,converged)):
                dest=Path(cfg.baseline_cache_dir)/f"{key}_task{i}.pt"
                if not dest.exists():
                    atomic_torch_save(dest,dict(loss=torch.tensor(loss,dtype=torch.float64),steps=n,converged=conv));count+=1
            return count
        except (KeyError,ValueError,TypeError):continue
    return 0


def historical_reference(output):
    source=Path(__file__).resolve().parents[1]/"results/reference-reports/forrester_benchmark.md"
    lines=["# Historical reference only", "", "Not aggregated with newly measured controlled/historical runs. Original uses different sample reweighting/evaluation; no direct statistical superiority claim.", ""]
    if source.exists():
        lines += [f"Source: `{source.name}` (existing historical report; not newly measured).", "",
                  "| Method | Seeds | Average Loss | CVaR0.8 |", "|---|---|---|---|"]
        lines += [s for s in source.read_text(encoding="utf-8").splitlines() if s.startswith("| MetaGameBO")]
        lines += ["",* [s for s in source.read_text(encoding="utf-8").splitlines() if s.startswith("- Paper:")]]
    else:lines.append("Historical report not bundled here. Supply the original report; no reference values are invented.")
    (output/"historical_reference.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main(argv=None):
    args=parser().parse_args(argv)
    if args.seeds<1 or not np.isfinite(args.hours) or args.hours<=0 or not np.isfinite(args.checkpoint_seconds) or args.checkpoint_seconds<=0:
        raise ValueError("positive seed count, hours and checkpoint interval required")
    planned=list(range(args.seeds))
    selected=args.seed_values if args.seed_values is not None else list(range(*args.seed_range)) if args.seed_range else planned
    if not selected or len(set(selected))!=len(selected) or not set(selected)<=set(planned):
        raise ValueError("selected seeds must be unique and within planned 0..N-1")
    protocols=["controlled","historical"] if args.protocol=="both" else [args.protocol]
    output=args.output/"pilot" if args.pilot else args.output
    output.mkdir(parents=True,exist_ok=True)
    if args.resume and args.resume.resolve()!=output.resolve():copy_missing(args.resume,output)
    torch.set_num_threads(1)
    if args.import_archive:
        audit=inventory_and_import(args.import_archive,output,protocols,args.variants,planned,args.pilot,args.device)
        print("[inventory]",{k:sum(r['decision']==k for r in audit['runs']) for k in ('imported','duplicate_success_preserved','reference_only')},flush=True)
    historical_reference(output)
    all_configs={p:{v:configuration(v,p,args.pilot,args.device) for v in args.variants} for p in protocols}
    write_json(output/"experiment_plan.json",dict(planned_seeds=planned,execution_seeds=selected,configurations=all_configs,pilot=args.pilot))
    for p,configs in all_configs.items():
        report(output/p,configs,planned,figures=not args.audit_only)
    if args.audit_only or args.report_only:return 0
    stop=[False]
    def request_stop(signum,frame):stop[0]=True
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,request_stop)
    deadline=time.monotonic()+max(0,args.hours*3600-60)
    def stopping():return stop[0] or time.monotonic()>=deadline
    def finish():
        for p,configs in all_configs.items():report(output/p,configs,planned)
    for seed in selected:
        for protocol,configs in all_configs.items():
            root=output/protocol
            for variant,c in configs.items():
                path=result_path(root,variant,seed);path.parent.mkdir(parents=True,exist_ok=True)
                if path.exists():
                    try:previous=json.loads(path.read_text())
                    except ValueError:previous={}
                    if validate_record(previous,c,seed):print(f"[skip] {protocol} {variant} seed={seed}",flush=True);continue
                    if previous.get("config") and previous["config"]!=c:
                        raise ValueError(f"configuration mismatch at {path}; use a new output root; existing result preserved")
                if stopping():finish();return 0
                tasks=make_meta_tasks(c["n_tasks"],c["n_per_task"],seed)
                episode=episode_metadata(tasks,c,seed)
                cfg=train_config(c,seed,device=args.device,baseline_cache_dir=str(root/"local_cache"),
                    checkpoint_path=str(path.with_suffix(".train.pt")),checkpoint_seconds=args.checkpoint_seconds,stop_requested=stopping)
                primed=prime_baseline_cache(root,c,seed,tasks,cfg,episode)
                g=game_config(c)
                opt=MetaGameBORemake(BOUNDS,seed=seed,cfg=cfg,game=g,t_start=g.t_start,t_end=g.t_end)
                write_json(path.parent/"config.json",c)
                print(f"[run] {protocol} {variant} seed={seed} baseline_cache_primed={primed}",flush=True)
                started=time.monotonic()
                try:
                    net,log=meta_train(tasks,cfg,*opt._selectors(),log_every=c["log_every"])
                    r=dict(status="success",variant=variant,seed=seed,config=c,completed_iterations=c["iters"],episode=episode,
                           training=asdict(log),runtime_seconds=log.final.get("meta_training_time",time.monotonic()-started),
                           provenance=dict(kind="native",baseline_cache_primed=primed),actual_device=log.final["device"])
                    add_history(r)
                    if not validate_record(r,c,seed):raise ValueError("post-run validation rejected incomplete/invalid metrics")
                    write_json(path,r)
                    print(f"[done] {protocol} {variant} seed={seed} avg={log.final['val_avg']:.6f} CVaR={log.final['val_cvar']:.6f}",flush=True)
                except Exception as error:
                    write_json(path,dict(status="interrupted" if isinstance(error,TrainingInterrupted) else "failed",variant=variant,seed=seed,
                        config=c,error=str(error),traceback=traceback.format_exc(),runtime_seconds=time.monotonic()-started))
                    print(f"[not complete] {protocol} {variant} seed={seed}: {error}",flush=True)
                report(root,configs,planned,figures=False)
            report(root,configs,planned)
    finish()
    # Explicit subset runs can succeed while the remaining planned seeds are still missing.
    failed=False
    for protocol,configs in all_configs.items():
        statuses=report(output/protocol,configs,planned,figures=False)
        failed |= any(set(statuses[v]['failed']+statuses[v]['invalid']) & set(selected) for v in configs)
    return int(failed)


if __name__=="__main__":raise SystemExit(main())
