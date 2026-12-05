"""Read-only archive inventory and conservative migration of audited complete runs.

Never execute archived source or deserialize archived pickle/torch checkpoints.
"""
import hashlib
import json
from pathlib import Path
import zipfile

from benchmarks.forrester import make_meta_tasks
from experiments.forrester_robust import write_json
from experiments.forrester_suite_config import ROOT, configuration, network_defaults, episode_metadata
from experiments.forrester_suite_report import result_path,validate_record,add_history

LEGACY_TRAINING_SHA="76b170d63810bd9123e1081c0f249909f12d6580c1150e1dc76ac19f89e2d267"
LEGACY_RUNNER_SHA="f2028e18043079d11ec08080dd49d0c87d5952e1c8c8f418072e91f933391435"


def archive_evidence(archive):
    paths={}
    for name in archive.namelist():
        if name.endswith("models/malibo/training.py"):
            prefix=name[:-len("models/malibo/training.py")]
            paths={n[len(prefix):]:n for n in archive.namelist() if n.startswith(prefix) and n.endswith(".py")}
            break
    hashes={n:hashlib.sha256(archive.read(p)).hexdigest() for n,p in paths.items()}
    code_hash=hashlib.sha256()
    for folder in ("models/malibo/","models/metagamebo_remake/"):
        for name in sorted(n for n in paths if n.startswith(folder) and "/" not in n[len(folder):]):
            code_hash.update(archive.read(paths[name]))
    for name in ("models/metrics.py","models/lfbo/weighting.py","benchmarks/forrester.py","experiments/forrester_robust.py"):
        if name in paths:code_hash.update(archive.read(paths[name]))
    audited=hashes.get("models/malibo/training.py")==LEGACY_TRAINING_SHA and hashes.get("experiments/forrester_robust.py")==LEGACY_RUNNER_SHA
    for name in ("models/malibo/meta_net.py","models/malibo/runtime.py","models/metagamebo_remake/model.py",
                 "models/metagamebo_remake/task_weighting.py","models/metagamebo_remake/game.py",
                 "models/metagamebo_remake/kdpp.py","models/lfbo/weighting.py","models/metrics.py","models/base.py","benchmarks/forrester.py"):
        audited=audited and hashes.get(name)==hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    return dict(audited_legacy=bool(audited),source_digest=code_hash.hexdigest(),source_hashes=hashes)


def legacy_variant(r):
    c=r.get("config",{});v=r.get("variant");p=c.get("policy",{})
    if v in ("A","E","C","D"):return v
    if v=="I" and p.get("t_end")==0.75 and p.get("uniform_mix")==0.2:return "I20"
    if v=="I" and p.get("t_end")==0.25 and p.get("uniform_mix")==0.05:return "I21"
    return None


def migrate_legacy(r,c,evidence,archive_name,entry):
    old=r.get("config",{})
    if not evidence["audited_legacy"] or old.get("source_digest")!=evidence["source_digest"]:
        raise ValueError("archived algorithm/training source is missing or not the audited version")
    if c["protocol"]!="controlled" or old.get("protocol")!="controlled":
        raise ValueError("historical KL-DRO previously used a different split; do not import as common row-level protocol")
    for key in ("iters","n_tasks","n_per_task","local_max_iters","local_patience","lr","weighting","val_frac","emb_weight","grad_clip","log_every","pilot","follower"):
        if old.get(key)!=c[key]:raise ValueError(f"mismatched setting: {key}")
    if old.get("bo_budget")!=0:raise ValueError("not a meta-training-only run")
    if old.get("device")!=c["requested_device"]:raise ValueError("requested device configuration differs")
    if {**network_defaults(),**old.get("network",{})}!=c["net"]:raise ValueError("network mismatch")
    if c["variant"]!="A" and old.get("policy")!=c["policy"]:raise ValueError("policy mismatch")
    seed=r["seed"]
    converted=dict(r,variant=c["variant"],config=c,completed_iterations=c["iters"],
        episode=episode_metadata(make_meta_tasks(c["n_tasks"],c["n_per_task"],seed),c,seed),
        provenance=dict(kind="audited_legacy_import",archive=str(archive_name),entry=entry,
                        original_config=old,original_variant=r["variant"],source_evidence=evidence,
                        note="Data/split/initialization hashes reconstructed from seed and verified deterministic source; original JSON retained."))
    if not validate_record(converted,c,seed):raise ValueError("incomplete iterations/logs, invalid final metrics or missing metadata")
    return add_history(converted)


def inventory_and_import(archives,output,protocols,variants,seeds,pilot=False,device="auto"):
    inventory=[];historical_seeds=set();reports=[]
    for filename in archives:
        with zipfile.ZipFile(filename) as archive:
            evidence=archive_evidence(archive)
            for entry in archive.namelist():
                if entry.endswith(".md") and any(k in entry for k in ("forrester_benchmark","forrester_remake_ablation","forrester_author_ablation")):
                    reports.append(dict(archive=str(filename),entry=entry))
                if not entry.endswith(".json") or not ("forrester" in entry.lower()):continue
                if not (Path(entry).name.startswith("seed") or "MetaGameBO__remake__s" in entry):continue
                try:r=json.loads(archive.read(entry))
                except (ValueError,UnicodeError):continue
                if r.get("method")=="MetaGameBO (remake)" and "config" not in r:
                    historical_seeds.add(r.get("seed"))
                    inventory.append(dict(archive=str(filename),entry=entry,seed=r.get("seed"),decision="reference_only",reason="historical JSON lacks complete configuration/source metadata"));continue
                variant=legacy_variant(r)
                item=dict(archive=str(filename),entry=entry,variant=variant or r.get("variant"),seed=r.get("seed"),status=r.get("status"),decision="not_selected")
                inventory.append(item)
                if variant not in variants or r.get("seed") not in seeds:continue
                for protocol in protocols:
                    c=configuration(variant,protocol,pilot,device)
                    try:
                        migrated=migrate_legacy(r,c,evidence,filename,entry)
                        migrated["provenance"]["original_result_sha256"]=hashlib.sha256(archive.read(entry)).hexdigest()
                        path=result_path(output/protocol,variant,r["seed"])
                        path.parent.mkdir(parents=True,exist_ok=True)
                        if path.exists():
                            present=json.loads(path.read_text())
                            if validate_record(present,c,r["seed"]):
                                item["decision"]="duplicate_success_preserved";continue
                            if present.get("config") and present["config"]!=c:
                                raise ValueError("existing output has different configuration; preserved; choose a fresh output root")
                        write_json(path,migrated);item["decision"]="imported";item["output"]=str(path)
                    except (ValueError,KeyError,TypeError) as error:
                        # Inventory documents every refusal; it does not pretend an excluded run failed training.
                        item.setdefault("rejections",{})[protocol]=str(error)
    audit=dict(historical_seed_list=sorted(s for s in historical_seeds if isinstance(s,int)),
               seed_conclusion="0..9 verified in historical raw JSON" if historical_seeds==set(range(10)) else "historical list incomplete; new common seed list is configured explicitly",
               reference_reports=reports,runs=inventory)
    write_json(output/"experiment_inventory.json",audit)
    return audit
