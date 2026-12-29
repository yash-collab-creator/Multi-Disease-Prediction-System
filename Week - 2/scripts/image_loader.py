"""Load only images selected by final manifests; never use identifier/filename/mask as model features."""
from pathlib import Path
from zipfile import ZipFile
import io
import hashlib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import h5py

ROOT=Path(__file__).resolve().parents[1]
SIZE=(224,224)

def load_manifest(module,split):
    if module not in {'pneumonia','brain_tumor'} or split not in {'train','validation','test'}:
        raise ValueError('Unrecognized module or split')
    path=ROOT/'prepared'/module/'image_manifest.csv'
    df=pd.read_csv(path,dtype={'pixel_sha256':str,'source_subject_hash':str,'group_id':str})
    return df[df.split==split].reset_index(drop=True)

def decode_row(module,row,archive_dir):
    """Per-image scaling only. Return (224,224,1) float32 [0,1], class integer."""
    archive_dir=Path(archive_dir)
    with ZipFile(archive_dir/row['archive']) as z:
        raw=z.read(row['source_member'])
    if module=='pneumonia':
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            rgb=im.convert('RGB')
            w,h=rgb.size
            digest=hashlib.sha256(f'{w}x{h}:'.encode()+rgb.tobytes()).hexdigest()
            image=rgb.convert('L')
    elif module=='brain_tumor':
        with h5py.File(io.BytesIO(raw)) as h:
            d=h['cjdata'];arr=np.asarray(d['image'])
            if int(np.asarray(d['label']).ravel()[0])-1!=int(row['label']):raise ValueError('Source label mismatch')
            digest=hashlib.sha256(str(arr.shape).encode()+arr.astype('<i4').tobytes()).hexdigest()
            # MATLAB storage order is transposed relative to NumPy display axes.
            a=arr.T.astype(np.float32);lo,hi=float(a.min()),float(a.max())
            if hi<=lo:raise ValueError('Constant MRI image')
            image=Image.fromarray(np.rint((a-lo)*(255/(hi-lo))).clip(0,255).astype(np.uint8))
    else:raise ValueError('Unrecognized image module')
    if digest!=row['pixel_sha256']:raise ValueError('Image does not match audited manifest')
    image=ImageOps.pad(image,SIZE,method=Image.Resampling.LANCZOS,color=0)
    return (np.asarray(image,dtype=np.float32)/255.)[...,None],int(row['label'])
