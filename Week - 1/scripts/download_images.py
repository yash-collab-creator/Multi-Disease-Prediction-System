#!/usr/bin/env python3
"""Download the original public dataset archives for private academic audit."""
import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import is_zipfile

ROOT=Path(__file__).resolve().parents[1]
SOURCES={
    "pneumonia":"paultimothymooney/chest-xray-pneumonia",
    "brain_tumor":"navoneel/brain-mri-images-for-brain-tumor-detection",
}

def download(module):
    path=ROOT/"datasets"/module/"dataset.zip"
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if is_zipfile(path):
            print(f"{module}: already exists; skipping (run verifier).")
            return
        raise RuntimeError(f"{path} exists but is not a ZIP. Move it before retrying.")
    url="https://www.kaggle.com/api/v1/datasets/download/"+SOURCES[module]
    partial=path.with_suffix(".part")
    sha=hashlib.sha256();size=0
    try:
        with urlopen(Request(url,headers={"User-Agent":"Week01-academic-audit"}),timeout=120) as response:
            expected=response.headers.get("Content-Length")
            if expected and shutil.disk_usage(path.parent).free < int(expected)+20*1024*1024:
                raise RuntimeError("Insufficient free storage for the archive.")
            with partial.open("wb") as out:
                while chunk:=response.read(1024*1024):
                    out.write(chunk);sha.update(chunk);size+=len(chunk)
                    if size%(100*1024*1024)==0: print(f"{module}: {size//(1024*1024)} MiB",flush=True)
        if not is_zipfile(partial):
            raise RuntimeError("Download is not a ZIP archive.")
        if expected is not None and size!=int(expected):
            raise RuntimeError("Incomplete download.")
        partial.replace(path)
        print(f"{module}: downloaded {size} bytes; SHA-256 {sha.hexdigest()}")
    except Exception:
        partial.unlink(missing_ok=True)
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("module",choices=["all",*SOURCES],nargs="?",default="all")
    p.add_argument("--acknowledge-research-terms",action="store_true",help="Confirm you reviewed dataset terms and will use downloads only for permitted academic audit.")
    args=p.parse_args()
    if not args.acknowledge_research_terms:
        p.error("Review the linked sources in dataset_info.md first; then use --acknowledge-research-terms.")
    failed=False
    for module in SOURCES if args.module=="all" else [args.module]:
        try:
            download(module)
        except Exception as e:
            failed=True
            print(f"{module}: {e}\nDownload manually from https://www.kaggle.com/datasets/{SOURCES[module]} and save the archive as datasets/{module}/dataset.zip.")
    return int(failed)
if __name__=="__main__": raise SystemExit(main())
