#!/usr/bin/env python3
"""Create the prepared train/validation/test images from pinned source manifests."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from image_loader import ROOT,load_manifest,decode_row

def main():
    p=argparse.ArgumentParser()
    p.add_argument('module',choices=['pneumonia','brain_tumor'])
    p.add_argument('--archive-dir',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    source=a.archive_dir or ROOT/'datasets'/a.module
    output=a.output or ROOT/'image_data'/a.module
    if output.exists() and any(output.iterdir()):raise ValueError('Output folder is not empty; choose a fresh directory.')
    for sp in ('train','validation','test'):
        df=load_manifest(a.module,sp)
        for i,row in df.iterrows():
            x,y=decode_row(a.module,row,source)
            target=output/sp/str(y)/f'{i:06d}.png';target.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(np.rint(x[...,0]*255).astype(np.uint8)).save(target)
        print(sp,len(df),'images written')
if __name__=='__main__':main()
