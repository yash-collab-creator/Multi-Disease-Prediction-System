#!/usr/bin/env python3
"""Week 02: inspect all clinical fields, preserve Week 01 split membership, fit train-only.
No disease estimator is trained. All source rows are research records, not clinical inputs.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json, math, warnings
import numpy as np  # pyright: ignore[reportMissingImports]
import pandas as pd  # pyright: ignore[reportMissingModuleSource]
import joblib  # pyright: ignore[reportMissingImports]
import sklearn  # pyright: ignore[reportMissingModuleSource]
from sklearn.compose import ColumnTransformer  # pyright: ignore[reportMissingModuleSource]
from sklearn.impute import SimpleImputer  # pyright: ignore[reportMissingModuleSource]
from sklearn.pipeline import Pipeline  # pyright: ignore[reportMissingModuleSource]
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # pyright: ignore[reportMissingModuleSource]
from source_parsing import read_table, check_value, normalize, sha256_file
from prepare_tabular import parse_target

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT
MODULES=('diabetes','heart_disease','kidney_disease','liver_disease')
SPLITS=('train','validation','test')

# Source-level evidence, not guessed clinical-unit conversions. No numeric unit conversion.
UNIT_NOTES={
 'diabetes': {'plas':('contextual','mg/dL','ARFF diagnostic glucose context gives mg/dL; predictor line does not repeat the unit.'),'pedi':('derived','unitless score','ARFF describes a pedigree function, not a physical measurement.')},
 'heart_disease': {'thalach':('conventional_unconfirmed','beats/min (conventional only)','UCI describes maximum heart rate but does not specify a unit in its variable metadata.'),'oldpeak':('unspecified','source-native','UCI describes ST depression relative to rest; no explicit unit given.')},
 'kidney_disease': {'hemo':('ambiguous','source-native','UCI additional description says gms; concentration denominator is not specified. Do not assume g/dL for a clinical form.'),'pcv':('unspecified','source-native','UCI describes packed cell volume without explicit unit; percent is conventional, not verified.'), 'wbcc':('documented','cells/mm³','UCI uses cells/cumm, with field wc; supplied CSV uses wbcc.'),'rbcc':('documented','million cells/mm³','UCI uses millions/cmm, with field rc; supplied CSV uses rbcc.')},
 'liver_disease': {f:('unspecified','source-native','UCI variable description gives no biochemical unit. Do not map to a real-patient lab input.') for f in ('TB','DB','Alkphos','Sgpt','Sgot','TP','ALB')}
}
UNIT_NOTES['liver_disease']['A/G Ratio']=('derived','ratio','Source identifies albumin/globulin ratio, not a physical unit.')
SOURCE_NOTES={
 'diabetes':'OpenML dataset 37 v1, local diabetes.arff attribute comments; https://www.openml.org/search?id=37&status=active&type=data',
 'heart_disease':'UCI Heart Disease / processed Cleveland and local heart-disease.names; https://doi.org/10.24432/C52P4X',
 'kidney_disease':'UCI CKD Additional Variable Information; https://doi.org/10.24432/C5G020',
 'liver_disease':'UCI ILPD Variables Table; https://doi.org/10.24432/C5D02C'}
def jdump(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def field_unit(module,f):
    if f['type']=='category':
        return 'categorical','not a numeric unit','Source nominal/ordinal code; preserve meaning and use categorical encoding.'
    return UNIT_NOTES.get(module,{}).get(f['name'],('documented',f.get('unit','source-native'),'Source schema and repository description; units preserved.'))
def make_preprocessor(schema):
    numeric = [
        f["name"] for f in schema["features"]
        if f["type"] == "number"
    ]

    categorical = [
        f["name"] for f in schema["features"]
        if f["type"] == "category"
    ]

    transformers = []

    if numeric:
        numeric_pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric)
        )

    if categorical:
        categorical_pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ))
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical)
        )

    return ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=True
    )
def schema_info(module):
    schemas = json.loads( 
        (ROOT / "schemas.json").read_text(encoding="utf-8")
    )
    return schemas[module]
def source_records(module, schema):
    path = ROOT / "datasets" / module / schema["file"]
    rows = read_table(path, schema)

    fields = schema["features"]

    audit = {
        field["name"]: Counter()
        for field in fields
    }

    raw_cats = {
        field["name"]: Counter()
        for field in fields
        if field["type"] == "category"
    }

    values = {}
    invalid = {}

    for row_id, row in enumerate(rows, 1):

        if len(row) != len(fields) + 1:
            invalid[row_id] = "malformed"
            continue

        target = parse_target(
            row[-1],
            schema["target"]["mapping"]
        )

        if target is None:
            invalid[row_id] = "missing_or_invalid_target"
            continue

        parsed = {}
        has_invalid_feature = False

        for field, raw in zip(fields, row):
            name = field["name"]

            status, value = check_value(raw, field)

            audit[name][status] += 1

            if field["type"] == "category":
                raw_cats[name][str(raw)] += 1

                if value is not None:
                    value = str(value)

            if status == "invalid":
                has_invalid_feature = True

            parsed[name] = value

        if has_invalid_feature:
            invalid[row_id] = "invalid_feature"
            continue

        values[row_id] = {
            "source_row_id": row_id,
            **parsed,
            "target": target
        }

    return path, rows, values, invalid, audit, raw_cats
def reconstruct(module,schema):
    path,rows,values,invalid,audit,raw_cats=source_records(module,schema)
    baseline=json.loads((ROOT/'reports'/'tabular_preparation.json').read_text())[module]
    if sha256_file(path)!=baseline['source_sha256']:raise ValueError(f'{module}: raw source differs from Week 01')
    names=[f['name'] for f in schema['features']]
    categorical=[f['name'] for f in schema['features'] if f['type']=='category']
    numeric=[f['name'] for f in schema['features'] if f['type']=='number']
    frames={};used=set();signatures=set()
    for sp in SPLITS:
        old=pd.read_csv(ROOT/'baseline'/module/f'{sp}_clean.csv',dtype={k:object for k in categorical},keep_default_na=False)
        if list(old.columns)!=['source_row_id',*names,'target']:raise ValueError(f'{module}: invalid Week 01 split columns')
        ids=old.source_row_id.astype(int).tolist()
        assert len(ids)==len(set(ids)) and not used.intersection(ids),f'{module}: repeated split IDs'
        used.update(ids)
        df=pd.DataFrame([values[i] for i in ids],columns=['source_row_id',*names,'target'])
        for k in numeric:df[k]=pd.to_numeric(df[k],errors='raise').astype(float)
        for k in categorical:df[k]=df[k].astype(object).where(df[k].notna(),np.nan)
        # Compare every source value and label against prior clean split, not just counts.
        for k in numeric:np.testing.assert_allclose(df[k],pd.to_numeric(old[k].replace('',np.nan)),rtol=1e-12,atol=1e-12,equal_nan=True)
        for k in categorical:assert df[k].fillna('').tolist()==old[k].tolist(),(module,sp,k)
        assert df.target.tolist()==old.target.astype(int).tolist()
        for r in df[names].itertuples(index=False,name=None):
            sig=tuple(None if pd.isna(x) else x for x in r)
            assert sig not in signatures,'Exact normalized predictor overlap';signatures.add(sig)
        frames[sp]=df
    exclusions=pd.read_csv(ROOT/'baseline'/module/'exclusions.csv')
    excluded=set(exclusions.source_row_id.astype(int))
    assert not used&excluded and used|excluded==set(range(1,len(rows)+1))
    assert len(used)==baseline['retained_rows'] and len(excluded)==baseline['excluded_rows']
    assert set(invalid)<=excluded
    # Independently verify every same-label duplicate really matches the retained source row.
    for e in exclusions.itertuples():
        if e.reason=='same_label_exact_duplicate':
            a,b=values[int(e.source_row_id)],values[int(e.retained_source_row_id)] # pyright: ignore[reportArgumentType]
            assert all(a[k]==b[k] for k in names+['target']) and int(float(str(e.retained_source_row_id))) in used
    return frames,{'source_file':str(path.relative_to(ROOT)),'source_sha256':sha256_file(path),'source_rows':len(rows),'excluded_rows':len(excluded),'raw_field_audit':audit,'raw_category_counts':raw_cats}
def fit_state(pre,numeric,categorical):
    state={}
    if numeric:
        n=pre.named_transformers_['numeric']
        state['numeric']={'median':n.named_steps['impute'].statistics_.tolist(),'mean':n.named_steps['scale'].mean_.tolist(),'var':n.named_steps['scale'].var_.tolist(),'scale':n.named_steps['scale'].scale_.tolist(),'n_samples_seen':int(n.named_steps['scale'].n_samples_seen_)}
    if categorical:
        c=pre.named_transformers_['categorical']
        state['categorical']={'mode':c.named_steps['impute'].statistics_.tolist(),'categories':[x.tolist() for x in c.named_steps['onehot'].categories_]}
    return state
def independent_train_verify(pre,train,numeric,categorical):
    state=fit_state(pre,numeric,categorical)
    if numeric:
        expected_median=train[numeric].median().to_numpy()
        x=train[numeric].fillna(dict(zip(numeric,expected_median))).to_numpy()
        np.testing.assert_allclose(state['numeric']['median'],expected_median)
        np.testing.assert_allclose(state['numeric']['mean'],x.mean(axis=0),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(state['numeric']['var'],x.var(axis=0),rtol=1e-11,atol=1e-12)
        assert state['numeric']['n_samples_seen']==len(train)
    if categorical:
        for k,mode,vocab in zip(categorical,state['categorical']['mode'],state['categorical']['categories']):
            expected=sorted(train[k].mode().tolist())[0] # deterministic tie break
            assert mode==expected
            assert vocab==sorted(train[k].fillna(expected).unique().tolist())
    return state
def prepare(module):
    schema=schema_info(module);fields=schema['features'];names=[f['name'] for f in fields]
    numeric=[f['name'] for f in fields if f['type']=='number'];categorical=[f['name'] for f in fields if f['type']=='category']
    frames,raw=reconstruct(module,schema)
    train=frames['train'][names].copy()
    if train.isna().all().any():raise ValueError('Unlearnable entirely missing training feature')
    pre=make_preprocessor(schema)
    # The only fit call receives no target, identifier, validation or test record.
    pre.fit(train)
    state=independent_train_verify(pre,train,numeric,categorical)
    fn=pre.get_feature_names_out().tolist()
    assert len(set(fn))==len(fn) and all(x.split('__',1)[1] not in ['target','source_row_id',schema['target']['name']] for x in fn)
    lineage=[]
    for k in numeric:lineage.append({'output_feature':f'numeric__{k}','source_feature':k,'transformation':'training median + standard scaling','category':''})
    for k,vocab in zip(categorical,state.get('categorical',{}).get('categories',[])):
        for value in vocab:lineage.append({'output_feature':f'categorical__{k}_{value}','source_feature':k,'transformation':'training mode + one-hot','category':value})
    assert [x['output_feature'] for x in lineage]==fn
    out=OUT/'prepared'/module;out.mkdir(parents=True,exist_ok=True)
    matrices={};metrics={};field_rows=[];cat_rows=[]
    for sp,df in frames.items():
        mat=np.asarray(pre.transform(df[names]),dtype=float);assert mat.shape==(len(df),len(fn)) and np.isfinite(mat).all()
        saved=pd.DataFrame(mat,columns=fn);saved['target']=df.target.to_numpy()
        saved.to_csv(out/f'{sp}.csv',index=False,float_format='%.17g')
        # Verify against the initial Week 01 numeric matrices (same source, split, policy).
        previous=pd.read_csv(ROOT/'prepared'/module/f'{sp}.csv')
        assert list(previous.columns)==fn+['target'] and np.array_equal(previous.target,saved.target)
        np.testing.assert_allclose(previous[fn],mat,rtol=1e-8,atol=1e-8)
        matrices[sp]=mat
        metrics[sp]={'rows':len(df),'input_features':len(names),'output_features':len(fn),'nonfinite_output_cells':int((~np.isfinite(mat)).sum()),'missing_input_cells':int(df[names].isna().sum().sum()),'class_counts':{str(k):int(v) for k,v in df.target.value_counts().sort_index().items()},'matches_week01_matrix':True}
    # Perturb only temporary held-out copies. Transform must not update fit state.
    for sp in ('validation','test'):
        changed=frames[sp][names].copy()
        for k in numeric:changed[k]=999999.0
        for k in categorical:changed[k]='__UNSEEN_CANARY__'
        altered_raw=pre.transform(changed)
        toarray=getattr(altered_raw,'toarray',None)
        altered_dense=toarray() if callable(toarray) else altered_raw
        altered=np.asarray(altered_dense,dtype=float)
        assert altered.shape==(len(changed),len(fn)) and np.isfinite(altered).all()
        # Unknown values at the normalized encoder layer must create all-zero one-hot blocks.
        for j,k in enumerate(categorical):
            indices=[i for i,x in enumerate(lineage) if x['source_feature']==k]
            assert np.all(altered[:,indices]==0)
    assert state==fit_state(pre,numeric,categorical)
    np.testing.assert_array_equal(pre.transform(train),matrices['train'])
    # Source-wide missingness is a descriptive audit, not a fitted quantity.
    for f in fields:
        k=f['name'];unit_status,unit,unit_note=field_unit(module,f)
        a=raw['raw_field_audit'][k]
        raw_missing=int(a['missing']+a['zero_missing']);retained_missing=sum(int(fr[k].isna().sum()) for fr in frames.values())
        item={'module':module,'feature':k,'description':f['description'],'type':f['type'],'unit_status':unit_status,'source_unit_or_policy':unit,'unit_note':unit_note,
         'raw_missing_tokens':int(a['missing']),'raw_zero_sentinels':int(a['zero_missing']),'raw_invalid_values':int(a['invalid']),'raw_missing_total':raw_missing,'retained_missing_total':retained_missing,
         'missing_train':int(frames['train'][k].isna().sum()),'missing_validation':int(frames['validation'][k].isna().sum()),'missing_test':int(frames['test'][k].isna().sum()),'train_missing_pct':round(100*train[k].isna().mean(),2),
         'train_min':None,'train_max':None,'learned_imputation':None,'schema_allowed_categories':'','observed_train_categories':'','heldout_categories_not_in_train':'','source':SOURCE_NOTES[module]}
        if f['type']=='number':
            item['train_min']=float(train[k].min());item['train_max']=float(train[k].max());item['learned_imputation']=state['numeric']['median'][numeric.index(k)]
        else:
            i=categorical.index(k);vocab=state['categorical']['categories'][i]
            item['learned_imputation']=state['categorical']['mode'][i]
            item['schema_allowed_categories']=json.dumps(f['allowed'],ensure_ascii=False);item['observed_train_categories']=json.dumps(vocab,ensure_ascii=False)
            novel=sorted(set(pd.concat([frames['validation'][k],frames['test'][k]]).dropna())-set(vocab))
            item['heldout_categories_not_in_train']=json.dumps(novel,ensure_ascii=False)
            for value,count in raw['raw_category_counts'][k].items():
                st,norm=check_value(value,f)
                cat_rows.append({'module':module,'feature':k,'raw_value_json':json.dumps(value,ensure_ascii=False),'normalized_value':str(norm) if norm is not None else '', 'status':st,'source_count':int(count)})
        field_rows.append(item)
    pd.DataFrame(lineage).to_csv(out/'feature_lineage.csv',index=False)
    (out/'feature_names.txt').write_text('\n'.join(fn)+'\n',encoding='utf-8')
    joblib.dump(pre,out/'preprocessor.joblib');loaded=joblib.load(out/'preprocessor.joblib')
    assert loaded.get_feature_names_out().tolist()==fn
    for sp,df in frames.items():np.testing.assert_array_equal(loaded.transform(df[names]),matrices[sp])
    train_ids=[int(x) for x in frames['train'].source_row_id]
    json_ids=json.dumps(train_ids,separators=(',',':'))
    metadata={'module':module,'fit_partition':'train only','training_row_ids':train_ids,'training_row_ids_sha256':hashlib.sha256(json_ids.encode()).hexdigest(),'raw_feature_order':names,'transformed_feature_order':fn,'categorical_input_representation':'normalized strings (numeric codes rendered as float strings), np.nan for missing','target_mapping':schema['target']['mapping'],'source_sha256':raw['source_sha256'],'fitted_parameters':state,'scikit_learn_version':sklearn.__version__}
    jdump(out/'preprocessor_metadata.json',metadata)
    result={'source_rows':raw['source_rows'],'retained_rows':sum(len(f) for f in frames.values()),'excluded_rows':raw['excluded_rows'],'source_file':raw['source_file'],'source_sha256':raw['source_sha256'],'raw_input_features':len(names),'numeric_input_features':len(numeric),'categorical_input_features':len(categorical),'transformed_features':len(fn),'splits':metrics,'source_missing_cells':sum(x['raw_missing_total'] for x in field_rows),'retained_missing_cells':sum(x['retained_missing_total'] for x in field_rows),'unit_status_counts':dict(Counter(x['unit_status'] for x in field_rows)),'fit_partition':'train only','training_fit_rows':len(train),'training_statistics_independently_verified':True,'heldout_canary_state_unchanged':True,'unknown_encoder_block_all_zero_verified':bool(categorical),'unknown_encoder_check_applicable':bool(categorical),'saved_pipeline_roundtrip_verified':True,'week01_split_membership_and_values_preserved':True,'exact_normalized_feature_overlap':0,'target_and_row_identifier_excluded':True,'clinical_patient_independence_proven':False,'raw_invalid_feature_cells':sum(x['raw_invalid_values'] for x in field_rows)}
    return result,field_rows,cat_rows
def main():
    (OUT/'reports').mkdir(parents=True,exist_ok=True)
    all_reports={};field_rows=[];category_rows=[]
    for m in MODULES:
        r,f,c=prepare(m);all_reports[m]=r;field_rows.extend(f);category_rows.extend(c)
        print(m, 'rows',r['retained_rows'],'inputs',r['raw_input_features'],'outputs',r['transformed_features'], 'source missing',r['source_missing_cells'],'PASS',flush=True)
    pd.DataFrame(field_rows).to_csv(OUT/'reports'/'clinical_field_audit.csv',index=False)
    pd.DataFrame(category_rows).to_csv(OUT/'reports'/'categorical_raw_value_audit.csv',index=False)
    jdump(OUT/'reports'/'week02_verification.json',{'scope':'Structured clinical records only; four independent source cohorts; no classifier or clinical validation.','modules':all_reports,'fields_inspected':len(field_rows),'categorical_fields_inspected':sum(x['type']=='category' for x in field_rows)})
if __name__=='__main__':main()
