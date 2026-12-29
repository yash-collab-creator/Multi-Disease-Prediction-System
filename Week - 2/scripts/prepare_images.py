#!/usr/bin/env python3
"""Audit and prepare disjoint image manifests; no model training."""
import argparse, hashlib, io, json, re, warnings
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np
import pandas as pd
from PIL import Image
import h5py
from sklearn.model_selection import StratifiedGroupKFold
from source_parsing import sha256_file

ROOT=Path(__file__).resolve().parents[1]
SEED=42
PNEUMONIA_EXPECTED_SHA='f569fe885b0f921e836f3d6bcc8d7b3442f5e0ca4db4533d06b8cf25d2114ea1'
FIGSHARE_META={
 'brainTumorDataPublic_1-766.zip':('3381290','74b949ad33f042e6e103523091cd1428',214401279),
 'brainTumorDataPublic_767-1532.zip':('3381296','7e8a875500d2c8a346f270538e29890e',217848429),
 'brainTumorDataPublic_1533-2298.zip':('3381293','8227bf6080cb71f15a88be8d25c79ae7',215563856),
 'brainTumorDataPublic_2299-3064.zip':('3381302','b378a80d6174e5317d59eb28430c6652',231679762),
 'cvind.mat':('7005344','5ea82eb3212c9fcb84290ccf0beb486d',5736),
 'README 2024.txt':('51340418','4188f7c30957e9673c3611613071bd6e',3303),
}
class UnionFind:
    def __init__(self,n):self.p=list(range(n))
    def find(self,x):
        while self.p[x]!=x:
            self.p[x]=self.p[self.p[x]];x=self.p[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.p[max(a,b)]=min(a,b)

def md5_file(path):
    h=hashlib.md5()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def group_hash(text):return hashlib.sha256(text.encode()).hexdigest()[:24]

def pneumonia_proxy(filename):
    m=re.match(r'^person(\d+)_',filename,re.I)
    if m:return 'person:'+str(int(m.group(1)))
    m=re.match(r'^(?:NORMAL2-)?IM-(\d+)-\d+',filename,re.I)
    return 'normal_im:'+str(int(m.group(1))) if m else None

def difference_hash(im):
    pixels=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
    return int(''.join('1' if v else '0' for v in (pixels[:,1:]>pixels[:,:-1]).ravel()),2)

def near_hash_pairs(records):
    # Four 16-bit blocks guarantee at least one matching block for distance <=3.
    buckets=defaultdict(list);found=set()
    for i,r in enumerate(records):
        v=r['dhash_int'];candidates=set()
        for k in range(4):candidates.update(buckets[(k,(v>>(16*k))&0xffff)])
        for j in candidates:
            if (v^records[j]['dhash_int']).bit_count()<=3:found.add((j,i))
        for k in range(4):buckets[(k,(v>>(16*k))&0xffff)].append(i)
    return found

def verify_near_candidates(records,candidates):
    # Hash collisions are common for X-rays. Require strong low-resolution intensity
    # agreement too: normalized mean absolute error <= .025 and correlation >= .995.
    thumbs=np.stack([r["thumb"] for r in records]).astype(np.float32)/255.0
    centered=thumbs-thumbs.mean(axis=1,keepdims=True)
    norms=np.linalg.norm(centered,axis=1,keepdims=True)
    unit=centered/np.maximum(norms,1e-12)
    confirmed=set()
    ordered=sorted(candidates)
    for start in range(0,len(ordered),256):
        batch=ordered[start:start+256]
        a=np.array([i for i,j in batch]); b=np.array([j for i,j in batch])
        mae=np.mean(np.abs(thumbs[a]-thumbs[b]),axis=1)
        corr=np.sum(unit[a]*unit[b],axis=1)
        confirmed.update(pair for pair,ok in zip(batch,(mae<=.025)&(corr>=.995)) if ok)
    return confirmed

def assign_components(records,near_pairs=()):
    uf=UnionFind(len(records))
    for key in ('proxy','pixel_sha256'):
        seen={}
        for i,r in enumerate(records):
            v=r[key]
            if v in seen:uf.union(i,seen[v])
            else:seen[v]=i
    for a,b in near_pairs:uf.union(a,b)
    for i,r in enumerate(records):r['group_id']=group_hash('component:'+records[uf.find(i)]['source_member'])

def remove_exact(records,priority):
    buckets=defaultdict(list)
    for r in records:buckets[r['pixel_sha256']].append(r)
    kept=[];excluded=[]
    for bucket in buckets.values():
        if len({r['label'] for r in bucket})>1:
            excluded.extend({**r,'reason':'conflicting_exact_pixel_labels'} for r in bucket);continue
        ordered=sorted(bucket,key=lambda r:(priority[r['source_split']],r['source_member']))
        kept.append(ordered[0]);excluded.extend({**r,'reason':'exact_pixel_duplicate'} for r in ordered[1:])
    return sorted(kept,key=lambda r:r['source_member']),excluded

def validate_manifest(kept,expected_labels):
    overlap={}
    for key in ['group_id','proxy','pixel_sha256']:
        groups=defaultdict(set)
        for row in kept:groups[row[key]].add(row['split'])
        overlap[key]=sum(len(x)>1 for x in groups.values())
        if overlap[key]:raise ValueError(f'{key} crosses splits: {overlap[key]}')
    split_counts={}
    for sp in ['train','validation','test']:
        rows=[r for r in kept if r['split']==sp];counts=Counter(str(r['label']) for r in rows)
        if set(counts)!=set(expected_labels):raise ValueError(f'class absent in {sp}: {counts}')
        split_counts[sp]={'images':len(rows),'classes':dict(sorted(counts.items())),'group_count':len({r['group_id'] for r in rows}),'source_proxy_count':len({r['proxy'] for r in rows})}
    return split_counts,overlap

def export(module,kept,excluded):
    out=ROOT/'prepared'/module;out.mkdir(parents=True,exist_ok=True)
    def clean(r):
        d={k:v for k,v in r.items() if k not in {'proxy','dhash_int','thumb'}}
        d['source_subject_hash']=group_hash(r['proxy']);return d
    pd.DataFrame([clean(r) for r in sorted(kept,key=lambda r:(r['split'],r['source_member']))]).to_csv(out/'image_manifest.csv',index=False)
    columns=list(clean(kept[0]))+['reason']
    pd.DataFrame([clean(r) for r in excluded],columns=columns).to_csv(out/'exclusions.csv',index=False)

def prepare_pneumonia(archive):
    if sha256_file(archive)!=PNEUMONIA_EXPECTED_SHA:raise ValueError('Pneumonia ZIP checksum differs from audited source.')
    with ZipFile(archive) as z:
        names=[]
        for name in z.namelist():
            q=PurePosixPath(name)
            if len(q.parts)==4 and q.parts[0]=='chest_xray' and q.parts[1] in {'train','val','test'} and q.parts[2] in {'NORMAL','PNEUMONIA'} and q.suffix.lower() in {'.jpg','.jpeg','.png'} and not q.name.startswith('.'):names.append(name)
        if len(names)!=5856 or len(set(names))!=5856:raise ValueError('Unexpected canonical tree')
        def inspect(name):
            q=PurePosixPath(name);pr=pneumonia_proxy(q.name)
            if pr is None:raise ValueError(f'Unrecognized filename proxy: {name}')
            raw=z.read(name)
            with warnings.catch_warnings():
                warnings.simplefilter('error',Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw)) as im:
                    im.load();rgb=im.convert('RGB');w,h=rgb.size
                    ph=hashlib.sha256(f'{w}x{h}:'.encode()+rgb.tobytes()).hexdigest();dh=difference_hash(rgb);thumb=np.asarray(rgb.convert('L').resize((64,64),Image.Resampling.LANCZOS)).ravel().copy()
            return {'archive':'dataset.zip','source_member':name,'source_split':q.parts[1],'proxy':pr,'label':int(q.parts[2]=='PNEUMONIA'),'pixel_sha256':ph,'dhash64':f'{dh:016x}','dhash_int':dh,'thumb':thumb}
        with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(inspect,sorted(names)))
    print('Pneumonia decoded:',len(records),flush=True)
    candidates=near_hash_pairs(records);near=verify_near_candidates(records,candidates);print("dHash candidates:",len(candidates),"confirmed similarity:",len(near),flush=True);assign_components(records,near)
    test_groups={r['group_id'] for r in records if r['source_split']=='test'}
    kept,excluded=remove_exact(records,{'test':0,'train':1,'val':2})
    final=[];dev=[]
    for r in kept:
        if r['source_split']=='test':r['split']='test';final.append(r)
        elif r['group_id'] in test_groups:excluded.append({**r,'reason':'development_group_overlaps_original_test'})
        else:dev.append(r)
    y=np.array([r['label'] for r in dev]);g=np.array([r['group_id'] for r in dev]);choices=[]
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    for t,v in cv.split(np.zeros(len(y)),y,g):
        if len(set(y[t]))==2 and len(set(y[v]))==2:choices.append((abs(len(v)/len(y)-.2)+abs(y[v].mean()-y.mean()),t,v))
    if not choices:raise ValueError('No feasible grouped validation split')
    _,tr,va=min(choices,key=lambda x:x[0])
    sp={int(i):'train' for i in tr}|{int(i):'validation' for i in va}
    for i,r in enumerate(dev):r['split']=sp[i];final.append(r)
    splits,overlap=validate_manifest(final,{'0','1'})
    by_name={r['source_member']:r['split'] for r in final}
    near_cross=sum(by_name.get(records[i]['source_member']) is not None and by_name.get(records[j]['source_member']) is not None and by_name[records[i]['source_member']]!=by_name[records[j]['source_member']] for i,j in near)
    if near_cross:raise ValueError('Perceptual hash crosses splits')
    export('pneumonia',final,excluded)
    return {'source_images':len(records),'retained_images':len(final),'excluded_images':len(excluded),'exclusion_reasons':dict(Counter(r['reason'] for r in excluded)),'archive_sha256':PNEUMONIA_EXPECTED_SHA,'splits':splits,'overlap_counts':overlap,'dhash_candidate_pairs_le_3':len(candidates),'near_similarity_pairs_after_secondary_check':len(near),'near_similarity_rule':'dHash Hamming <=3 AND grayscale 64x64 mean absolute error <=.025 AND centered correlation >=.995','perceptual_hash_cross_split_pairs':near_cross,'test_policy':'Keep original test apart from exact duplicated or contradictory images; quarantine development components linked to test; create grouped validation from remaining train+val.','limitation':'Source filename proxies are conservative and may collide; actual patient independence is not proven. dHash and second-stage intensity similarity are heuristic, not exhaustive near-duplicate detection.'}

def prepare_brain(directory):
    for name,(_,md5,size) in FIGSHARE_META.items():
        p=directory/name
        if not p.is_file() or p.stat().st_size!=size or md5_file(p)!=md5:raise ValueError(f'Figshare missing or checksum mismatch: {name}')
    with h5py.File(directory/'cvind.mat') as h:folds=np.asarray(h['cvind']).ravel().astype(int)
    if len(folds)!=3064 or set(folds)!={1,2,3,4,5}:raise ValueError('Unexpected source folds')
    records=[];pids=defaultdict(set)
    for name in FIGSHARE_META:
        if not name.endswith('.zip'):continue
        with ZipFile(directory/name) as z:
            for member in z.namelist():
                if not member.endswith('.mat'):continue
                i=int(Path(member).stem)
                with h5py.File(io.BytesIO(z.read(member))) as h:
                    d=h['cjdata'];pid=''.join(chr(int(v)) for v in np.asarray(d['PID']).ravel()).strip()
                    label=int(np.asarray(d['label']).ravel()[0])-1
                    image=np.asarray(d['image'])
                    if not pid or label not in {0,1,2} or image.ndim!=2 or not np.isfinite(image).all() or np.ptp(image.astype(np.float64))<=0:raise ValueError(f'Unusable record {member}')
                    pix=hashlib.sha256(str(image.shape).encode()+image.astype('<i4').tobytes()).hexdigest()
                fold=int(folds[i-1]);pids[pid].add(fold);split='test' if fold==1 else 'validation' if fold==2 else 'train'
                records.append({'archive':name,'source_member':member,'source_split':split,'split':split,'source_fold':fold,'proxy':pid,'label':label,'pixel_sha256':pix})
    if len(records)!=3064 or len({r['source_member'] for r in records})!=3064:raise ValueError('Incomplete slices')
    if len(pids)!=233 or any(len(x)>1 for x in pids.values()):raise ValueError('Unexpected patient/fold membership')
    records.sort(key=lambda r:int(Path(r['source_member']).stem));assign_components(records)
    kept,excluded=remove_exact(records,{'test':0,'validation':1,'train':2})
    groups=defaultdict(set)
    for r in kept:groups[r['group_id']].add(r['split'])
    final=[];priority={'test':0,'validation':1,'train':2}
    for r in kept:
        if r['split']!=min(groups[r['group_id']],key=priority.get):excluded.append({**r,'reason':'cross_fold_exact_component'})
        else:final.append(r)
    splits,overlap=validate_manifest(final,{'0','1','2'})
    export('brain_tumor',final,excluded)
    return {'source_images':len(records),'source_patient_ids':len(pids),'source_patient_cross_fold_groups':sum(len(x)>1 for x in pids.values()),'retained_images':len(final),'excluded_images':len(excluded),'exclusion_reasons':dict(Counter(r['reason'] for r in excluded)),'source_fold_counts':dict(sorted(Counter(int(r['source_fold']) for r in records).items())),'splits':splits,'overlap_counts':overlap,'target_mapping':{'0':'meningioma','1':'glioma','2':'pituitary tumor'},'source_license':'CC BY 4.0, DataCite DOI 10.6084/m9.figshare.1512427.v8','partition':'Official folds 3–5 train, fold 2 validation, fold 1 test; group by source PID.','limitation':'Tumor type classification only; no healthy/no tumor class. Historical two-hospital cohort; no clinical evaluation.'}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pneumonia',type=Path,default=ROOT/'datasets'/'pneumonia'/'dataset.zip')
    p.add_argument('--brain-dir',type=Path,default=ROOT/'datasets'/'brain_tumor')
    p.add_argument('--module',choices=['all','pneumonia','brain_tumor'],default='all')
    a=p.parse_args()
    path=ROOT/'reports'/'image_preparation.json'
    report=json.loads(path.read_text()) if path.exists() else {}
    if a.module in ('all','brain_tumor'):
        report['brain_tumor']=prepare_brain(a.brain_dir)
        print('Brain MRI',report['brain_tumor']['splits'],flush=True)
    if a.module in ('all','pneumonia'):
        report['pneumonia']=prepare_pneumonia(a.pneumonia)
        print('Pneumonia',report['pneumonia']['splits'],flush=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
if __name__=='__main__':main()
