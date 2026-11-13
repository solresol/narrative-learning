#!/usr/bin/env python3
"""Read-only matched-split baselines; supplemental, not an exact old-suite replay."""
import argparse, hashlib, json, platform
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import psycopg2
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from modules.baseline_data import load_data, available_split_ids, evaluation_metadata
from historical_reanalysis import scores, write_csv, json_default


def pipeline(name, numeric, categorical):
    transform = ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numeric),
        ('categorical', make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore', sparse_output=False)), categorical),
    ])
    estimator = {'majority': DummyClassifier(strategy='most_frequent'),
                 'logistic': LogisticRegression(max_iter=10000, random_state=0),
                 'tree': DecisionTreeClassifier(random_state=0)}[name]
    return make_pipeline(transform, estimator)


def run(output):
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    conn = psycopg2.connect(dbname='narrative', port=5433)
    conn.set_session(readonly=True, isolation_level='REPEATABLE READ')
    cur=conn.cursor(); cur.execute("select current_setting('server_version_num')::int,pg_current_snapshot()::text")
    version,snapshot=cur.fetchone()
    if version < 180000: raise RuntimeError('PG18 required')
    cur.execute('select dataset,config_file from datasets order by dataset')
    configs=cur.fetchall(); results=[]; predictions=[]; metadata=[]
    for dataset,path in configs:
        cfg=SimpleNamespace(**json.loads(Path(path).read_text()))
        for split in available_split_ids(conn,cfg):
            train,test=load_data(conn,cfg,split)
            key,target=cfg.primary_key.lower(),cfg.target_field.lower()
            train=train.sort_values(key); test=test.sort_values(key)
            feature_cols=[c for c in train.columns if c not in {key,target,'holdout','validation'}]
            X=train[feature_cols].copy(); Z=test[feature_cols].copy()
            numeric=[]; categorical=[]; coercions={}
            for c in feature_cols:
                try:
                    numeric_train=pd.to_numeric(X[c], errors='raise')
                except (ValueError,TypeError):
                    X[c]=X[c].fillna('__MISSING__').astype(str); Z[c]=Z[c].fillna('__MISSING__').astype(str);categorical.append(c)
                else:
                    X[c]=numeric_train; converted=pd.to_numeric(Z[c],errors='coerce')
                    coercions[c]=int((converted.isna() & Z[c].notna()).sum())
                    Z[c]=converted; numeric.append(c)
            if train[target].isna().any() or test[target].isna().any(): raise RuntimeError('Missing target')
            labels=sorted(set(train[target].astype(str)))
            if not set(test[target].astype(str)).issubset(labels): raise RuntimeError('Unseen test outcome label')
            if len(labels)!=2: raise RuntimeError('Expected binary outcome')
            y=np.array([labels.index(str(v)) for v in train[target]])
            truth=np.array([labels.index(str(v)) for v in test[target]])
            meta=evaluation_metadata(cfg,split,train,test)
            meta.update(dataset=dataset,features=feature_cols,numeric=numeric,categorical=categorical,test_numeric_coercions=coercions,labels=labels)
            metadata.append(meta)
            for name in ('majority','logistic','tree'):
                model=pipeline(name,numeric,categorical);model.fit(X,y);pred=model.predict(Z)
                results.append({'dataset':dataset,'split_id':split,'baseline':name,'test':scores(truth,pred)})
                for entity,t,p in zip(test[key],truth,pred):predictions.append({'dataset':dataset,'split_id':split,'baseline':name,'entity_id':str(entity),'truth':labels[t],'prediction':labels[p]})
    conn.rollback();conn.close()
    write_csv(out/'metrics.csv',results);write_csv(out/'predictions.csv',predictions)
    manifest={'policy':'matched-split-supplemental-baselines-v1','source_port':5433,'source_server_version':version,'snapshot':snapshot,'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'cohorts':metadata,'notes':['Raw DB unchanged. No model API calls.','Fit preprocessing and estimator on TRAIN only. Validation unused.','Default logistic C=1, max_iter=10000; default unrestricted tree; random_state=0. No hyperparameter search.','Supplemental reproducible baseline rerun, NOT identical to historical seven-method suite.','Legacy stored lower confidence bounds are not point accuracy.'], 'source_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest['source_dependencies']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['modules/baseline_data.py','historical_reanalysis.py']+[str(path) for _,path in configs]}
    manifest['artifacts']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,default=json_default)+'\n')
    print(json.dumps(results,default=json_default))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    run(parser.parse_args().output)
