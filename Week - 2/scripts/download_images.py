#!/usr/bin/env python3
"""Fetch pinned source archives, with checksums. Use only for permitted research."""
import argparse, hashlib, shutil
from pathlib import Path
from urllib.request import urlopen, Request
from prepare_images import FIGSHARE_META, PNEUMONIA_EXPECTED_SHA, md5_file, sha256_file
ROOT=Path(__file__).resolve().parents[1]

def fetch(url,p,expected,algorithm,size=None):
    digest=md5_file if algorithm=='md5' else sha256_file
    if p.exists():
        if digest(p)==expected and (size is None or p.stat().st_size==size):print('Already verified:',p.name);return
        raise ValueError(f'Existing file differs from source: {p}. Move it away first.')
    p.parent.mkdir(parents=True,exist_ok=True)
    partial=p.with_name(p.name+'.part')
    h=hashlib.new(algorithm);total=0
    try:
        with urlopen(Request(url,headers={'User-Agent':'Python-Research-Dataset-Downloader'}),timeout=120) as res:
            length=int(res.headers.get('Content-Length') or size or 0)
            if length and shutil.disk_usage(p.parent).free<length+20*1024*1024:raise OSError('Insufficient free space.')
            with partial.open('wb') as out:
                while block:=res.read(1024*1024):
                    h.update(block);out.write(block);total+=len(block)
        if h.hexdigest()!=expected or (size is not None and total!=size):raise ValueError('Downloaded file failed expected checksum/size.')
        partial.replace(p);print('Verified:',p.name,total)
    except Exception:
        partial.unlink(missing_ok=True);raise

def main():
    p=argparse.ArgumentParser()
    p.add_argument('module',choices=['all','pneumonia','brain_tumor'],default='all',nargs='?')
    p.add_argument('--acknowledge-research-terms',action='store_true')
    a=p.parse_args()
    if not a.acknowledge_research_terms:p.error('Review dataset_info.md and confirm permitted research use.')
    if a.module in ('all','brain_tumor'):
        for name,(file_id,md5,size) in FIGSHARE_META.items():
            fetch(f'https://ndownloader.figshare.com/files/{file_id}',ROOT/'datasets'/'brain_tumor'/name,md5,'md5',size)
    if a.module in ('all','pneumonia'):
        fetch('https://www.kaggle.com/api/v1/datasets/download/paultimothymooney/chest-xray-pneumonia',ROOT/'datasets'/'pneumonia'/'dataset.zip',PNEUMONIA_EXPECTED_SHA,'sha256',2463365435)
if __name__=='__main__':main()
