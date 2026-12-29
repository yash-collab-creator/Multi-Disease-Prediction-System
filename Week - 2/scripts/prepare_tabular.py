#!/usr/bin/env python3
"""Prepare clean, stratified, train-only preprocessed tables. No disease estimator is trained."""
import json, hashlib, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import sklearn, joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split  # pyright: ignore[reportMissingModuleSource]
from source_parsing import read_table, check_value, normalize, MISSING, sha256_file

ROOT=Path(__file__).resolve().parents[1]
SEED=42
MODULES=('diabetes','heart_disease','kidney_disease','liver_disease')

def parse_target(raw,mapping):
    target=normalize(raw)
    if target not in mapping:
        try:
            v=float(target)
            if math.isfinite(v) and v.is_integer() and str(int(v)) in mapping:
                target=str(int(v))
        except (ValueError,TypeError):
            pass
    return mapping.get(target)

def prepare(module):
    schema = json.loads(
        (ROOT / "schemas.json").read_text(encoding="utf-8")
    )[module]
    source=ROOT/'datasets'/module/schema['file']
    rows=read_table(source,schema)
    fields=schema['features']
    names=[x['name'] for x in fields]
    numeric=[x['name'] for x in fields if x['type']=='number']
    categorical=[x['name'] for x in fields if x['type']=='category']
    groups=defaultdict(list);excluded=[];missing_count=defaultdict(int)
    for row_id,row in enumerate(rows,1):
        if len(row)!=len(fields)+1:
            excluded.append([row_id,'malformed','']);continue
        label=parse_target(row[-1],schema['target']['mapping'])
        if label is None:
            excluded.append([row_id,'missing_or_invalid_target','']);continue
        values=[];invalid=False
        for raw,field in zip(row,fields):
            status,val=check_value(raw,field)
            if status=='invalid':invalid=True
            if status in {'missing','zero_missing'}:missing_count[field['name']]+=1
            values.append(str(val) if field['type']=='category' and val is not None else val)
        if invalid:
            excluded.append([row_id,'invalid_feature','']);continue
        # Nulls and normalized category values are part of the exact feature signature.
        groups[tuple(values)].append((row_id,label))
    cleaned=[]
    for vals,items in groups.items():
        if len({y for _,y in items})>1:
            excluded.extend([row_id,'conflicting_exact_feature_group',''] for row_id,_ in items)
            continue
        row_id,label=items[0]
        cleaned.append([row_id,*vals,label])
        excluded.extend([other,'same_label_exact_duplicate',row_id] for other,_ in items[1:])
    frame=pd.DataFrame(cleaned,columns=['source_row_id',*names,'target']).sort_values('source_row_id').reset_index(drop=True)
    for c in numeric:frame[c]=pd.to_numeric(frame[c],errors='raise').astype(float)
    for c in categorical:frame[c]=frame[c].astype(object).where(frame[c].notna(),np.nan)
    tr,rest=train_test_split(frame,test_size=.30,stratify=frame.target,random_state=SEED)
    va,te=train_test_split(rest,test_size=.50,stratify=rest.target,random_state=SEED)
    splits={'train':tr,'validation':va,'test':te}
    if any(tr[c].isna().all() for c in names):raise ValueError('Entirely missing training column; review first.')
    transformers=[]
    if numeric:transformers.append(('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric))
    if categorical:transformers.append(('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),categorical))
    pre=ColumnTransformer(transformers,remainder='drop',verbose_feature_names_out=True)
    pre.fit(tr[names])
    feature_names=pre.get_feature_names_out().tolist()
    out=ROOT/'baseline'/module;out.mkdir(parents=True,exist_ok=True)
    summary={'source_rows':len(rows),'retained_rows':len(frame),'excluded_rows':len(excluded),'source_sha256':sha256_file(source),'missing_values_before_imputation':dict(missing_count),'exclusion_reasons':pd.Series([e[1] for e in excluded],dtype='str').value_counts().to_dict(),'features_after_encoding':len(feature_names),'splits':{},'patient_id_available':False,'split_scope':'stratified source records; exact normalized feature duplicates handled; true patient separation cannot be proven','preprocessor_fit_split':'train only','seed':SEED,'scikit_learn_version':sklearn.__version__}
    signatures={}
    for split,df in splits.items():
        df=df.sort_values('source_row_id')
        x=pre.transform(df[names])
        x_dense=np.asarray(x if isinstance(x,np.ndarray) else getattr(x,'toarray')())
        if not np.isfinite(x_dense).all():raise ValueError('Non-finite transformed values.')
        raw=df.copy();raw.to_csv(out/f'{split}_clean.csv',index=False)
        prepared=pd.DataFrame(x_dense,columns=feature_names)
        prepared['target']=df.target.to_numpy()
        prepared.to_csv(out/f'{split}.csv',index=False,float_format='%.10g')
        signatures[split]={tuple(None if pd.isna(v) else v for v in row) for row in df[names].itertuples(index=False,name=None)}
        counts=df.target.value_counts().sort_index()
        if len(counts)!=2:raise ValueError('Class absent from a split.')
        summary['splits'][split]={'rows':len(df),'class_counts':{str(k):int(v) for k,v in counts.items()},'missing_after_preprocessing':int(np.count_nonzero(~np.isfinite(x_dense)))}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        if signatures[a]&signatures[b]:raise ValueError('Cross-split duplicate predictor rows.')
    summary['exact_feature_overlap_across_splits']=0
    pd.DataFrame(excluded,columns=['source_row_id','reason','retained_source_row_id']).to_csv(out/'exclusions.csv',index=False)
    joblib.dump(pre,out/'preprocessor.joblib')
    (out/'preprocessor_metadata.json').write_text(json.dumps({'feature_order_raw':names,'feature_order_transformed':feature_names,'numeric_columns':numeric,'categorical_columns':categorical,'categorical_input_representation':'normalized source category as string or missing','source_target_mapping':schema['target']['mapping'],'fit_row_ids':sorted(int(i) for i in tr.source_row_id),'scikit_learn_version':sklearn.__version__},indent=2),encoding='utf-8')
    return summary

def main():
    result={m:prepare(m) for m in MODULES}
    (ROOT/'reports'/'tabular_preparation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    for m,s in result.items():print(m,s['retained_rows'],{k:v['rows'] for k,v in s['splits'].items()},s['exclusion_reasons'])
if __name__=='__main__':main()
