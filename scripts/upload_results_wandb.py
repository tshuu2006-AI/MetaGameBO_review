"""Import archived experiment evidence into W&B without retraining or metric changes.

Default is dry-run. ZIP source is never executed; pickle/checkpoints are never loaded.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import zipfile
from contextlib import contextmanager


ENTITY="phuochcmusfit-university-of-science-hcm-vnu"
PROJECT="metagamebo-midterm-2026"
BASE_URL="https://api.forge.coreweave.com"


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def variant_name(record):
    v=record.get("variant");p=record.get("config",{}).get("policy") or {}
    if v=="I":
        if (p.get("t_end"),p.get("uniform_mix"))==(.75,.2):return "I20"
        if (p.get("t_end"),p.get("uniform_mix"))==(.25,.05):return "I21"
        return "I-custom"
    return v


def normalize(record):
    """Preserve recorded values; normalize field names only."""
    c=record.get("config")
    if not c or not isinstance(record.get("seed"),int) or not record.get("variant"):
        raise ValueError("missing variant, seed or configuration")
    if c.get("protocol") not in ("controlled","historical") or not isinstance(c.get("pilot"),bool):
        raise ValueError("protocol/pilot metadata unverified")
    log=record.get("training",{} if record.get("status") in ("failed","interrupted") else None)
    if not isinstance(log,dict):raise ValueError("missing structured training log")
    v=variant_name(record);protocol=c.get("protocol","unknown");status=record.get("status","unknown")
    points=[];its=log.get("iteration",[])
    arrays={"train/avg_task_loss":log.get("avg_task_loss",[]),"train/cvar_0_8":log.get("cvar_task_loss",[]),
            "val/avg_task_loss":log.get("val_avg_task_loss",[]),"val/cvar_0_8":log.get("val_cvar_task_loss",[])}
    if any(len(a)!=len(its) for a in arrays.values()):raise ValueError("inconsistent training curve lengths")
    ds=log.get("diagnostics",[])
    diag_keys={"ess":"task/ess","normalized_ess":"task/normalized_ess","entropy":"task/entropy", "normalized_entropy":"task/normalized_entropy",
               "max_weight":"task/max_weight","min_weight":"task/min_weight","kl_uniform":"task/kl_uniform",
               "scheduled_temperature":"temperature/scheduled","effective_temperature":"temperature/effective","gradient_norm":"optimization/gradient_norm",
               "local_model_time":"timing/local_model_seconds","meta_training_time":"timing/training_elapsed_seconds"}
    for i,it in enumerate(its):
        row={"iteration":int(it),**{k:float(a[i]) for k,a in arrays.items()}}
        d=ds[i] if i<len(ds) else {}
        for src,dest in diag_keys.items():
            value=d.get(src)
            if isinstance(value,(int,float)) and math.isfinite(value):row[dest]=value
        if d.get("effective_temperature") is not None and d.get("scheduled_temperature") is not None:
            row["task/adaptive_ess_active"]=int(d["effective_temperature"]>d["scheduled_temperature"]+1e-6)
        if any(not math.isfinite(x) for x in row.values()):raise ValueError("nonfinite recorded metric")
        points.append(row)
    f=log.get("final",{})
    if status=="success":
        if not its or its[-1]!=c.get("iters",0)-1:raise ValueError("success lacks final training iteration")
        if any(not isinstance(f.get(k),(int,float)) or not math.isfinite(f[k]) for k in ("train_avg","train_cvar","val_avg","val_cvar")):
            raise ValueError("success lacks finite final metrics")
        # Original final metrics are post-update; append that actual evaluation, not an interpolated value.
        points.append({"iteration":c["iters"],"train/avg_task_loss":f["train_avg"],"train/cvar_0_8":f["train_cvar"],
                       "val/avg_task_loss":f["val_avg"],"val/cvar_0_8":f["val_cvar"]})
    old=record.get("provenance",{}).get("original_config",c)
    signature=dict(old);signature.pop("variant",None)
    if v in ("A","B"):signature["policy"]={"leader":"cvar_kde" if v=="A" else "uniform"}
    scientific=dict(config=signature,variant=v,protocol=protocol,seed=record["seed"])
    metrics=dict(points=[{k:x for k,x in p.items() if not k.startswith("timing/")} for p in points],
                 final={k:f.get(k) for k in ("train_avg","train_cvar","val_avg","val_cvar")},status=status)
    cohort=signature.get("source_digest") or digest(signature.get("sources",signature))
    return dict(variant=v,protocol=protocol,seed=record["seed"],status=status,pilot=bool(c.get("pilot")),cohort=cohort,
                config=c,points=points,summary=f,runtime=record.get("runtime_seconds"),
                scientific_id=digest(scientific),metrics_id=digest(metrics),record=record)


@contextmanager
def result_entries(path):
    if path.is_dir():
        yield ((p.relative_to(path).as_posix(),p.read_bytes) for p in path.rglob("*.json") if p.is_file())
    else:
        with zipfile.ZipFile(path) as z:
            yield ((n,lambda n=n:z.read(n)) for n in z.namelist() if n.endswith(".json"))


def inventory(paths,variants=None,include_pilot=False):
    unique={};excluded=[]
    for path in paths:
        with result_entries(path) as entries:
            for entry,read in entries:
                if not re.search(r"(?:^|/)seed\d+\.json$",entry) and "MetaGameBO__remake__s" not in entry:continue
                raw=read()
                try:
                    record=json.loads(raw);r=normalize(record)
                    if variants and r["variant"] not in variants:continue
                    if r["pilot"] and not include_pilot:continue
                except (ValueError,KeyError,TypeError,UnicodeError) as error:
                    excluded.append(dict(archive=str(path),entry=entry,reason=str(error)));continue
                source=dict(archive=str(path),entry=entry,sha256=hashlib.sha256(raw).hexdigest())
                key=r["scientific_id"]
                if key in unique:
                    if unique[key]["metrics_id"]!=r["metrics_id"]:
                        raise ValueError(f"Conflicting metrics for same config/seed: {path}:{entry}; select archives explicitly")
                    unique[key]["sources"].append(source)
                else:
                    r.update(sources=[source],raw=raw,run_id="evidence-"+key[:24]);unique[key]=r
    return list(unique.values()),excluded


def upload(r,args,wandb,api):
    remote_path=f"{args.entity}/{args.project}/{r['run_id']}"
    if args.mode=="online":
        try:existing=api.run(remote_path)
        except wandb.errors.CommError as error:
            # Never treat auth, permission or service failure as proof of absence.
            if "could not find run" not in str(error).lower() and "not found" not in str(error).lower():raise
            existing=None
        if existing is not None:
            if existing.summary.get("evidence/import_complete") and existing.summary.get("evidence/metrics_sha256")==r["metrics_id"]:
                print("SKIP uploaded",remote_path);return
            raise RuntimeError(f"Existing incomplete/different import preserved: {remote_path}; inspect it before retrying")
    settings=wandb.Settings(disable_git=True,x_disable_stats=True)
    run=wandb.init(entity=args.entity,project=args.project,id=r["run_id"],name=f"Forrester-{r['variant']}-seed{r['seed']}-{r['protocol']}-{r['cohort'][:8]}",
        group=f"forrester-{r['protocol']}-{'pilot' if r['pilot'] else 'main'}-{r['cohort'][:10]}",job_type="retrospective-results-import",mode=args.mode,
        dir=str(args.output),resume="never",settings=settings,
        tags=["backfilled","forrester",r["variant"],r["protocol"],r["status"]],
        config=dict(variant=r["variant"],seed=r["seed"],protocol=r["protocol"],pilot=r["pilot"],backfilled=True,source_cohort=r["cohort"],
                    original_experiment_config=r["config"],source_locations=r["sources"],
                    metric_type="meta-training classifier weighted BCE; NOT BO regret"))
    try:
        run.define_metric("iteration")
        for prefix in ("train/*","val/*","task/*","temperature/*","optimization/*","timing/*"):
            run.define_metric(prefix,step_metric="iteration")
        for row in r["points"]:run.log(row)
        f=r["summary"]
        for src,dest in (("train_avg","final/train_avg"),("train_cvar","final/train_cvar_0_8"),("val_avg","final/val_avg"),("val_cvar","final/val_cvar_0_8")):
            if isinstance(f.get(src),(int,float)):run.summary[dest]=f[src]
        run.summary["original/runtime_seconds"]=r["runtime"]
        run.summary["original/training_status"]=r["status"]
        run.summary["evidence/metrics_sha256"]=r["metrics_id"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);(tmp/"original_result.json").write_bytes(r["raw"])
            (tmp/"provenance.json").write_text(json.dumps(dict(sources=r["sources"],scientific_id=r["scientific_id"],metrics_sha256=r["metrics_id"]),indent=2),encoding="utf-8")
            artifact=wandb.Artifact(r["run_id"]+"-raw",type="experiment-evidence")
            artifact.add_file(str(tmp/"original_result.json"));artifact.add_file(str(tmp/"provenance.json"))
            run.log_artifact(artifact).wait() if args.mode=="online" else run.log_artifact(artifact)
        # This is import completion, never a claim that an originally failed training run succeeded.
        run.summary["evidence/import_complete"]=True
        run.finish()
    except BaseException:
        run.finish(exit_code=1);raise


def attach_archives(args,wandb,api):
    for path in args.archives:
        if path.is_dir():
            print("Original ZIP unavailable for extracted directory; per-run JSON artifacts are retained:",path);continue
        h=hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
        sha=h.hexdigest();run_id="archive-"+sha[:24]
        if args.mode=="online":
            try:old=api.run(f"{args.entity}/{args.project}/{run_id}")
            except wandb.errors.CommError as error:
                if "could not find run" not in str(error).lower() and "not found" not in str(error).lower():raise
                old=None
            if old is not None:
                if old.summary.get("evidence/import_complete") and old.summary.get("evidence/archive_sha256")==sha:
                    print("SKIP archive already uploaded:",path.name);continue
                raise RuntimeError("Incomplete archive import exists; inspect it before retrying")
        with wandb.init(entity=args.entity,project=args.project,id=run_id,name="Archive: "+path.name,
            job_type="evidence-archive",tags=["archive-evidence"],mode=args.mode,dir=str(args.output),resume="never",
            settings=wandb.Settings(disable_git=True,x_disable_stats=True),config=dict(archive=path.name,sha256=sha)) as run:
            artifact=wandb.Artifact(run_id,type="original-results-archive",metadata=dict(original_filename=path.name,sha256=sha))
            artifact.add_file(str(path),name=path.name)
            logged=run.log_artifact(artifact)
            if args.mode=="online":logged.wait()
            run.summary["evidence/archive_sha256"]=sha;run.summary["evidence/import_complete"]=True


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archives",nargs="+",type=Path,required=True)
    ap.add_argument("--entity",default=ENTITY);ap.add_argument("--project",default=PROJECT)
    ap.add_argument("--base-url",default=BASE_URL)
    ap.add_argument("--mode",choices=["dry-run","offline","online"],default="dry-run")
    ap.add_argument("--variants",nargs="+");ap.add_argument("--include-pilot",action="store_true")
    ap.add_argument("--output",type=Path,default=Path("wandb_evidence_import"))
    ap.add_argument("--limit",type=int)
    ap.add_argument("--attach-original-archives",action="store_true",help="also attach each complete ZIP once as an evidence artifact")
    args=ap.parse_args(argv);args.output.mkdir(parents=True,exist_ok=True)
    records,excluded=inventory(args.archives,args.variants,args.include_pilot)
    if args.limit is not None:records=records[:args.limit]
    manifest=dict(entity=args.entity,project=args.project,base_url=args.base_url,
        runs=[{k:r[k] for k in ("run_id","variant","seed","status","protocol","pilot","sources","metrics_id")} for r in records],excluded=excluded,
        note="No training is executed. Archive filenames do not determine completed seed counts. Raw evidence is attached per run, not entire ZIP datasets.")
    (args.output/"import_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    for r in records:print(r["run_id"],r["variant"],r["seed"],r["protocol"],r["status"],"copies",len(r["sources"]))
    print("Unique runs:",len(records),"excluded:",len(excluded))
    print("Actual completed seed IDs:",sorted({r['seed'] for r in records if r['status']=='success'}))
    if args.mode=="dry-run":return manifest
    import wandb
    api=None
    if args.mode=="online":
        wandb.login(host=args.base_url)
        api=wandb.Api(overrides={"base_url":args.base_url})
        # Check exact existing project before any run writes; do not create a misspelled project.
        if api.project(args.project,entity=args.entity) is None:raise ValueError("Project not found or inaccessible")
    import os
    os.environ["WANDB_BASE_URL"]=args.base_url
    for r in records:upload(r,args,wandb,api)
    if args.attach_original_archives:attach_archives(args,wandb,api)
    return manifest


if __name__=="__main__":main()
