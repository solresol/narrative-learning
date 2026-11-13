#!/usr/bin/env python3
"""Read-only, cohort-explicit repair of historical narrative evaluations.

Never calls a model or changes PostgreSQL. Produces new versioned CSV/JSON
artifacts; raw records and legacy outputs are left untouched.
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess
from datetime import datetime, timezone
import numpy as np
import psycopg2
from scipy.stats import beta

POLICY = "2026-11-11-v2-complete-train-validation-earliest-round-test-unavailable-if-incomplete"


def ident(value):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("Unsafe configured identifier")
    return value.lower()


def json_default(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=json_default, separators=(",", ":")).encode()).hexdigest()


def scores(truth, prediction):
    n = len(truth)
    valid = prediction >= 0
    observed = int(valid.sum())
    correct = int(((truth == prediction) & valid).sum())
    missing = n - observed
    complete = n > 0 and missing == 0
    return {"expected": n, "observed": observed, "missing_or_invalid": missing,
            "correct": correct, "complete": complete,
            "accuracy": correct / n if complete else None,
            "observed_only_accuracy": correct / observed if observed else None,
            "pessimistic_accuracy": correct / n if n else None,
            "optimistic_accuracy": (correct + missing) / n if n else None,
            "ci_low": float(beta.ppf(.025, correct, n-correct+1)) if complete and correct else (0.0 if complete else None),
            "ci_high": float(beta.ppf(.975, correct+1, n-correct)) if complete and correct < n else (1.0 if complete else None)}


def choose_round(rounds):
    eligible = [r for r in rounds if r["train"]["complete"] and r["validation"]["complete"]]
    return min(eligible, key=lambda r: (-min(r["train"]["accuracy"], r["validation"]["accuracy"]), r["round_id"])) if eligible else None


def vote(predictions):
    values = np.stack(predictions)
    if len(values) % 2 == 0:
        raise ValueError("Historical repair only supports odd binary ensembles")
    result = (values.sum(axis=0) > len(values)//2).astype(np.int8)
    result[(values < 0).any(axis=0)] = -1
    return result


def flatten(row):
    result = {}
    for key, value in row.items():
        if isinstance(value, dict):
            result.update({f"{key}_{k}": v for k, v in value.items()})
        elif isinstance(value, (list, tuple)):
            result[key] = json.dumps(value, default=json_default)
        else:
            result[key] = value
    return result


def write_csv(path, rows):
    rows = [flatten(row) for row in rows]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    conn = psycopg2.connect(dbname=args.database, port=args.port)
    conn.set_session(readonly=True, isolation_level="REPEATABLE READ")
    cur = conn.cursor()
    cur.execute("select current_setting('server_version_num')::int,current_setting('port'),current_database(),pg_current_snapshot()::text")
    version, port, db, snapshot = cur.fetchone()
    if version < 180000 or str(port) != str(args.port):
        raise RuntimeError("Refusing unverified server version/port")
    cur.execute("select id,dataset,model,ignore from investigations order by id")
    investigations = {r[0]: dict(zip(("id","dataset","model","ignore"),r)) for r in cur.fetchall()}
    cur.execute("select model,training_model,inference_model,example_count,patience from models order by model")
    models = {r[0]: dict(zip(("model","trainer","executor","examples","patience"),r)) for r in cur.fetchall()}
    cur.execute("select dataset,config_file from datasets order by dataset")
    datasets = cur.fetchall()
    all_rounds, singles, ensembles, cohort_rows, selected_summary, issues = [], [], [], [], [], []
    raw_audit = []
    prediction_file = (out / "selected_predictions.csv").open("w",newline="")
    prediction_writer = csv.writer(prediction_file)
    prediction_writer.writerow(["dataset","split_id","investigation_id","round_id","model","partition","entity_id","truth","prediction"])
    for dataset, config_file in datasets:
        cfg = json.loads(Path(config_file).read_text())
        table, splits, key, target = [ident(cfg[x]) for x in ("table_name","splits_table","primary_key","target_field")]
        rounds_table, inf_table = ident(cfg["rounds_table"]),ident(dataset+"_inferences")
        cur.execute(f"select s.split_id,m.{key}::text,m.{target}::text,s.holdout,s.validation from {table} m join {splits} s on s.{key}=m.{key} order by s.split_id,m.{key}::text COLLATE \"C\"")
        memberships = cur.fetchall()
        if any(r[2] is None or r[3] is None or r[4] is None or (r[4] and not r[3]) for r in memberships):
            raise RuntimeError(f'{dataset}: missing target or invalid partition flags')
        labels = sorted({r[2] for r in memberships})
        if len(labels)!=2:
            raise RuntimeError(f"{dataset}: not binary")
        cohorts = {}
        for split_id in sorted({r[0] for r in memberships}):
            rows = [r for r in memberships if r[0]==split_id]
            ids=[r[1] for r in rows]
            if len(set(ids)) != len(ids): raise RuntimeError("Duplicate cohort IDs")
            y=np.array([labels.index(r[2]) for r in rows],dtype=np.int8)
            partitions=np.array(["train" if not r[3] else "validation" if r[4] else "test" for r in rows])
            masks={part: partitions==part for part in ("train","validation","test")}
            cohort_hash=digest(rows)
            cohorts[split_id]={"ids":ids,"index":dict(zip(ids,range(len(ids)))),"truth":y,"partition":partitions,"masks":masks,"hash":cohort_hash}
            cohort_rows.append({"dataset":dataset,"split_id":split_id,"cohort_sha256":cohort_hash,"labels":labels,"train":int(masks['train'].sum()),"validation":int(masks['validation'].sum()),"test":int(masks['test'].sum())})
        cur.execute(f"select round_id,split_id,investigation_id,round_start,round_completed from {rounds_table} order by round_id")
        raw_rounds=cur.fetchall()
        arrays={r[0]:np.full(len(cohorts[r[1]]["ids"]),-1,dtype=np.int8) for r in raw_rounds if r[1] in cohorts}
        rounds_map={r[0]:r for r in raw_rounds}
        # No narrative text, credentials or API stderr need to enter this export.
        cur.execute(f"select round_id,{key}::text,prediction::text from {inf_table} order by round_id,{key}::text COLLATE \"C\"")
        inference_rows=cur.fetchall()
        seen=set()
        for round_id,entity_id,prediction in inference_rows:
            if (round_id,entity_id) in seen: raise RuntimeError("Duplicate inference")
            seen.add((round_id,entity_id))
            if round_id not in arrays:
                issues.append({"dataset":dataset,"round_id":round_id,"reason":"unknown split or round"});continue
            cohort=cohorts[rounds_map[round_id][1]]
            if entity_id not in cohort["index"]:
                issues.append({"dataset":dataset,"round_id":round_id,"reason":"inference outside round split","entity_id":entity_id});continue
            if prediction not in labels:
                issues.append({"dataset":dataset,"round_id":round_id,"reason":"invalid prediction label","entity_id":entity_id});continue
            arrays[round_id][cohort["index"][entity_id]]=labels.index(prediction)
        raw_audit.append({"dataset":dataset,"round_rows":len(raw_rounds),"inference_rows":len(inference_rows),"membership_sha256":digest(memberships),"round_metadata_sha256":digest(raw_rounds),"inference_labels_sha256":digest(inference_rows)})
        grouped={}
        for round_id,split_id,inv_id,started,completed in raw_rounds:
            if split_id not in cohorts or inv_id not in investigations:
                issues.append({"dataset":dataset,"round_id":round_id,"reason":"orphan round or split"});continue
            inv=investigations[inv_id]
            if inv["dataset"]!=dataset: raise RuntimeError("Investigation dataset mismatch")
            co=cohorts[split_id]
            result={"dataset":dataset,"split_id":split_id,"cohort_sha256":co["hash"],"investigation_id":inv_id,"model":inv["model"],"ignored":inv["ignore"],"round_id":round_id,"round_start":started,"round_completed":completed}
            for part,mask in co["masks"].items(): result[part]=scores(co['truth'][mask],arrays[round_id][mask])
            result['eligible_for_selection']=result['train']['complete'] and result['validation']['complete']
            all_rounds.append(result)
            if not inv['ignore']:grouped.setdefault((inv_id,split_id),[]).append(result)
        selected=[]
        for (inv_id,split_id),rounds in sorted(grouped.items()):
            chosen=choose_round(rounds)
            if chosen is None:
                issues.append({"dataset":dataset,"investigation_id":inv_id,"split_id":split_id,"reason":"no complete training/validation round"});continue
            chosen=dict(chosen)
            chosen.update(models[chosen['model']])
            chosen['selection_score']=min(chosen['train']['accuracy'],chosen['validation']['accuracy'])
            singles.append(chosen);selected.append(chosen)
            co=cohorts[split_id]
            for index,entity in enumerate(co['ids']):
                pred=int(arrays[chosen['round_id']][index])
                prediction_writer.writerow([dataset,split_id,inv_id,chosen['round_id'],chosen['model'],co['partition'][index],entity,labels[int(co['truth'][index])],labels[pred] if pred>=0 else ''])
        for split_id,co in cohorts.items():
            eligible=[r for r in selected if r['split_id']==split_id]
            candidate_results=[]
            for combo in itertools.combinations(eligible,3):
                predictions=vote([arrays[r['round_id']] for r in combo])
                result={"dataset":dataset,"split_id":split_id,"cohort_sha256":co['hash'],"k":3,"investigation_ids":[r['investigation_id'] for r in combo],"models":[r['model'] for r in combo],"round_ids":[r['round_id'] for r in combo],"trainers":[r['trainer'] for r in combo],"executors":[r['executor'] for r in combo],"system_release_date":None,"release_date_status":"not independently verified; no trend fit"}
                result['distinct_configurations']=len({r['model'] for r in combo})
                result['distinct_trainers']=len({r['trainer'] for r in combo})
                result['ensemble_scope']='distinct configurations' if result['distinct_configurations']==3 else 'includes repeated configuration'
                for part,mask in co['masks'].items():result[part]=scores(co['truth'][mask],predictions[mask])
                ensembles.append(result);candidate_results.append(result)
            if eligible:
                best_single=min(eligible,key=lambda r:(-r['validation']['accuracy'],r['investigation_id']))
                selected_summary.append({"dataset":dataset,"split_id":split_id,"kind":"single","models":[best_single['model']],"round_ids":[best_single['round_id']],"validation":best_single['validation'],"test":best_single['test']})
            distinct_candidates=[r for r in candidate_results if r['distinct_configurations']==3]
            if distinct_candidates:
                best=min(distinct_candidates,key=lambda r:(-r['validation']['accuracy'],tuple(r['investigation_ids'])))
                selected_summary.append({"dataset":dataset,"split_id":split_id,"kind":"ensemble3","models":best['models'],"round_ids":best['round_ids'],"validation":best['validation'],"test":best['test']})
        print(dataset,len(raw_rounds),len(selected),"selected singles",flush=True)
    prediction_file.close()
    conn.rollback();conn.close()
    for name,rows in [('round_metrics',all_rounds),('selected_singles',singles),('ensembles',ensembles),('cohorts',cohort_rows),('selected_summary',selected_summary),('issues',issues)]:write_csv(out/(name+'.csv'),rows)
    manifest={"policy":POLICY,"created_utc":datetime.now(timezone.utc).isoformat(),"source_database":db,"source_port":port,"server_version_num":version,"snapshot":snapshot,"source_git_commit":subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),"source_code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"raw_audit":raw_audit,"counts":{"rounds":len(all_rounds),"selected_singles":len(singles),"ensembles":len(ensembles),"issues":len(issues)},"notes":["Original records unchanged; no API calls","Incomplete TRAIN/VALIDATION rounds excluded before round selection","Round selection max(min(train,validation)); earliest round-ID tie break","Combination and best-single selection use validation only; deterministic ID ties; summary ensembles require three distinct model configurations","Incomplete selected TEST evaluations retain their selected round, primary accuracy/CI unavailable, bounds exported","All three ensemble members must have a valid prediction for a test row to be evaluable","Split cohorts never pooled","No release-date trend is fitted until trainer/executor dates and aliases verified"]}
    manifest['config_sha256']={str(path):hashlib.sha256(Path(path).read_bytes()).hexdigest() for _,path in datasets}
    (out/'selected_summary.json').write_text(json.dumps(selected_summary,indent=2,default=json_default)+'\n')
    manifest['artifacts']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,default=json_default)+'\n')
    (out/'selected_summary.json').write_text(json.dumps(selected_summary,indent=2,default=json_default)+'\n')
    print(json.dumps(manifest['counts']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',default='narrative')
    parser.add_argument('--port',type=int,default=5433)
    parser.add_argument('--output',required=True)
    run(parser.parse_args())
