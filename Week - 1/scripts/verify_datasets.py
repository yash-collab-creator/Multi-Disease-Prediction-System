#!/usr/bin/env python3
"""Read-only audit of independent Week 01 datasets. No model training or row changes."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
import warnings

ROOT = Path(__file__).resolve().parents[1]
MISSING = {"", "?", "nan", "na", "null", "none"}
EXTENSIONS = {".jpg", ".jpeg", ".png"}

def normalize(value):
    return str(value).replace("\\t", "").strip().lower()

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def number(value):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("non-finite value")
    return v

def read_table(path, schema):
    text = path.read_text(encoding="utf-8-sig")
    expected = [x["name"] for x in schema["features"]] + [schema["target"]["name"]]
    fmt = schema["format"]
    if fmt == "arff":
        attrs, rows, in_data = [], [], False
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if in_data:
                rows.append(line)
            elif line.lower() == "@data":
                in_data = True
            elif line.lower().startswith("@attribute"):
                m = re.match(r"@attribute\s+(?:'([^']+)'|\"([^\"]+)\"|(\S+))\s+", line, re.I)
                if not m:
                    raise ValueError("Malformed ARFF attribute")
                attrs.append(next(x for x in m.groups() if x is not None))
        if attrs != expected or not in_data:
            raise ValueError(f"Unexpected ARFF schema: {attrs}; expected {expected}")
        return list(csv.reader(rows))
    reader = list(csv.reader(io.StringIO(text)))
    reader = [row for row in reader if any(value.strip() for value in row)]
    if fmt == "header_csv":
        actual = [x.strip() for x in reader.pop(0)]
        if actual != expected:
            raise ValueError(f"Unexpected CSV headers: {actual}; expected {expected}")
    return reader

def check_value(raw, feature):
    value = normalize(raw)

    if value in MISSING:
        return "missing", None

    try:
        if feature["type"] == "number":
            value = number(value)

            if feature.get("integer") and not value.is_integer():
                return "invalid", None

            if "minimum" in feature and value < feature["minimum"]:
                return "invalid", None

            if feature.get("zero_is_missing") and value == 0:
                return "zero_missing", None

            return "valid", value

        allowed = feature["allowed"]

        if all(isinstance(item, (int, float)) for item in allowed):
            value = number(value)

        if value in allowed:
            return "valid", value

    except (ValueError, TypeError):
        return "invalid", None

    return "invalid", None

def audit_table(schema, path):
    if not path.is_file():
        return {"status": "MISSING", "required_file": path.name}
    rows = read_table(path, schema)
    features = schema["features"]
    mapping = schema["target"]["mapping"]
    counts, raw_targets = Counter(), Counter()
    miss, zeros, invalid = Counter(), Counter(), Counter()
    duplicates = Counter()
    feature_to_labels = defaultdict(set)
    malformed = missing_target = invalid_target = eligible_structural = eligible_complete = 0
    for row in rows:
        if len(row) != len(features) + 1:
            malformed += 1
            continue
        target = normalize(row[-1])
        raw_targets[row[-1]] += 1
        if target in MISSING:
            missing_target += 1
            continue
        if target not in mapping:
            # Integer labels written with a decimal point are common.
            try:
                nv = number(target)
                if nv.is_integer() and str(int(nv)) in mapping:
                    target = str(int(nv))
            except ValueError:
                pass
        if target not in mapping:
            invalid_target += 1
            continue
        label = mapping[target]
        counts[str(label)] += 1
        vals, bad, incomplete = [], False, False
        for raw, f in zip(row, features):
            kind, value = check_value(raw, f)
            vals.append(value)
            if kind == "missing":
                miss[f["name"]] += 1
                incomplete = True
            elif kind == "zero_missing":
                zeros[f["name"]] += 1
                incomplete = True
            elif kind == "invalid":
                invalid[f["name"]] += 1
                bad = True
        if not bad:
            eligible_structural += 1
            if not incomplete:
                eligible_complete += 1
            key = tuple(vals)
            duplicates[(key, label)] += 1
            feature_to_labels[key].add(label)
    duplicate_count = sum(v - 1 for v in duplicates.values() if v > 1)
    conflicting = sum(len(v) > 1 for v in feature_to_labels.values())
    status = "AUDITED_REVIEW_REQUIRED"
    if malformed or missing_target or invalid_target or invalid or len(counts) != 2:
        status = "AUDITED_ISSUES"
    return dict(status=status,file=path.name,sha256=sha256_file(path),rows=len(rows),expected_rows=schema["source_expected_count"],features=len(features),raw_target_counts=dict(raw_targets),binary_label_counts=dict(counts),malformed_rows=malformed,missing_targets=missing_target,invalid_targets=invalid_target,structurally_eligible_rows=eligible_structural,complete_case_rows=eligible_complete,missing_by_feature=dict(miss),zero_missing_by_feature=dict(zeros),invalid_by_feature=dict(invalid),extra_duplicate_rows_after_normalization=duplicate_count,identical_feature_groups_with_conflicting_labels=conflicting,notes=["Counts are based on preserved source values. No values were imputed or dropped.", "Duplicates may be repeated measurements or distinct patients; audit before deciding.", "Separate all future preprocessing and splits by disease. Missing predictor values are not automatic exclusions; never impute labels."])

def audit_images(schema, archive):
    try:
        from PIL import Image
    except ImportError:
        return {"status":"ERROR","error":"Pillow is required: python -m pip install -r requirements.txt"}
    module = schema["module"]
    if not archive.exists():
        return {"status":"MISSING","required_file":"dataset.zip (or extracted canonical folders)"}
    # Only one documented canonical tree. Other mirrors and Apple metadata are ignored.
    prefixes = {"brain_tumor":("brain_tumor_dataset",), "pneumonia":("chest_xray",)}
    prefix = prefixes[module]
    mapping = schema["target"]["mapping"]
    split_names = schema["source_splits"]
    def candidate(name, root):
        q = PurePosixPath(name)
        parts = q.parts
        if q.suffix.lower() not in EXTENSIONS or any(p.startswith(".") or p == "__MACOSX" for p in parts):
            return None
        if tuple(parts[:len(root)]) != root:
            return None
        remainder = parts[len(root):]
        if module == "brain_tumor" and len(remainder) == 2:
            split,label = "unsplit",remainder[0].lower()
        elif module == "pneumonia" and len(remainder) == 3:
            split,label = remainder[0].lower(),remainder[1].lower()
        else:
            return None
        if split not in split_names or label not in mapping:
            return None
        return split,label
    z = ZipFile(archive) if archive.is_file() else None
    if z:
        names = [info.filename for info in z.infolist() if not info.is_dir()]
        sizes = {info.filename:(info.CRC,info.file_size) for info in z.infolist()}
        load = z.read
    else:
        names = sorted(str(x.relative_to(archive).as_posix()) for x in archive.rglob("*") if x.is_file())
        sizes = {}
        load = lambda name: (archive/name).read_bytes()
    try:
        def select_images(folder):
            selected_images = []

            for name in names:
                result = candidate(name, folder)

                if result is not None:
                    selected_images.append((name, result))

            return selected_images

        selected = select_images(prefix)

        if not selected:
            prefix = ()
            selected = select_images(prefix)
        if not selected:
            return {"status":"MISSING" if not any(PurePosixPath(n).suffix.lower() in EXTENSIONS for n in names) else "ERROR","error":"No files in expected canonical split/class folders"}
        mirror_root = () if module=="brain_tumor" else ("chest_xray","chest_xray")
        selected_names = {x[0] for x in selected}
        mirror = [name for name in names if candidate(name,mirror_root) and name not in selected_names]
        # Compare the archive mirror using path-relative CRC/size, no image bytes exposed.
        mirror_match = None
        if z and mirror:
            primary_map={"/".join(PurePosixPath(p).parts[len(prefix):]):sizes[p] for p,_ in selected}
            mirror_map={"/".join(PurePosixPath(p).parts[len(mirror_root):]):sizes[p] for p in mirror}
            mirror_match=primary_map == mirror_map
        def check(item):
            name,(split,label)=item
            try:
                raw=load(name)
                byte_hash=hashlib.sha256(raw).hexdigest()
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(io.BytesIO(raw)) as im:
                        im.verify()
                    with Image.open(io.BytesIO(raw)) as im:
                        im.load()
                        if im.format not in {"JPEG","PNG"}:
                            raise ValueError("unsupported decoded image format")
                        w,h=im.size
                        if w<=0 or h<=0: raise ValueError("invalid dimensions")
                        rgb=im.convert("RGB")
                        pix_hash=hashlib.sha256(f"{w}x{h}:".encode()+rgb.tobytes()).hexdigest()
                        return name,split,label,byte_hash,pix_hash,w,h,im.mode,None
            except Exception as exc:
                return name,split,label,None,None,None,None,None,f"{type(exc).__name__}: {exc}"
        counts=Counter(); split_counts=defaultdict(Counter); modes=Counter()
        raw_groups=defaultdict(list); pixel_groups=defaultdict(list); patient_groups=defaultdict(set)
        corrupt=[]; widths=[]; heights=[]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for name,split,label,bhash,phash,w,h,mode,error in pool.map(check, selected):
                if error:
                    corrupt.append({"relative_file":name,"issue":error})
                    continue
                enc=str(mapping[label]); counts[enc]+=1;split_counts[split][enc]+=1;modes[mode]+=1
                raw_groups[bhash].append((name,split,enc));pixel_groups[phash].append((name,split,enc))
                widths.append(w);heights.append(h)
                if module=="pneumonia":
                    match=re.match(r"(person\d+)_", PurePosixPath(name).name, re.I)
                    if match: patient_groups[match.group(1).lower()].add(split)
        def dup_stats(groups):
            extra_duplicates = 0
            cross_split_groups = 0
            conflicting_label_groups = 0

            for group in groups.values():
                extra_duplicates += max(len(group) - 1, 0)

                splits = {item[1] for item in group}
                labels = {item[2] for item in group}

                if len(splits) > 1:
                    cross_split_groups += 1

                if len(labels) > 1:
                    conflicting_label_groups += 1

            return {
                "extra_duplicates": extra_duplicates,
                "cross_split_groups": cross_split_groups,
                "conflicting_label_groups": conflicting_label_groups
            }
        expected_pairs={(sp,str(v)) for sp in split_names for v in mapping.values()}
        actual_pairs={(sp,k) for sp,cs in split_counts.items() for k,v in cs.items() if v}
        stats=dup_stats(pixel_groups)
        status="AUDITED_REVIEW_REQUIRED"
        if corrupt or expected_pairs!=actual_pairs or stats["cross_split_groups"] or stats["conflicting_label_groups"]:
            status="AUDITED_ISSUES"
        if module=="brain_tumor":
            status="AUDITED_RIGHTS_AND_PROVENANCE_HOLD"
        return dict(status=status,archive=archive.name,archive_bytes=archive.stat().st_size if z else None,archive_sha256=sha256_file(archive) if z else None,canonical_root="/".join(prefix) or ".",archive_member_count=len(names),selected_image_files=len(selected),source_expected_count=schema["source_expected_count"],decoded_images=sum(counts.values()),binary_label_counts=dict(counts),split_counts={k:dict(v) for k,v in split_counts.items()},mirror_files_ignored=len(mirror),mirror_crc_size_matches=mirror_match,unselected_members=len(names)-len(selected),corrupt_images=corrupt,byte_duplicate_stats=dup_stats(raw_groups),decoded_rgb_duplicate_stats=stats,filename_person_id_overlap_count=sum(len(v)>1 for v in patient_groups.values()),image_modes=dict(modes),width_range=[min(widths),max(widths)] if widths else None,height_range=[min(heights),max(heights)] if heights else None,missing_split_class_pairs=sorted(expected_pairs-actual_pairs),notes=["Source reported count can differ from the actual archive; actual decoded counts are authoritative for this run.", "Canonical folder only; mirror directory and Apple resource forks excluded.","Exact decoded RGB duplicates are detected; near-duplicates, unknown patient identity and annotation accuracy require further review.", "Filename person-number overlap is a limited proxy, not patient-level validation.", "Images were accessed for audit only; they are not packaged in this delivery."])
    finally:
        if z: z.close()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pneumonia",type=Path,help="Path to source ZIP or extracted root")
    ap.add_argument("--brain-tumor",type=Path,help="Path to source ZIP or extracted root")
    ap.add_argument("--output",type=Path,default=ROOT/"reports"/"verification.json")
    args=ap.parse_args()
    result={"generated_at_utc":datetime.now(timezone.utc).isoformat(),"purpose":"Week 01 source-file audit; no clinical validation and no model training","modules":{}}
    schemas = json.loads(
        (ROOT / "schemas.json").read_text(encoding="utf-8")
    )

    for mod, schema in sorted(schemas.items()):
        path=ROOT/"datasets"/mod/schema["file"]
        print("Auditing",mod,flush=True)
        try:
            if schema["input_type"]=="patient_records":
                audit=audit_table(schema,path)
            else:
                override={"pneumonia":args.pneumonia,"brain_tumor":args.brain_tumor}[mod]
                audit=audit_images(schema,override or (path if path.exists() else path.parent))
        except Exception as exc:
            audit={"status":"ERROR","error":f"{type(exc).__name__}: {exc}"}
        result["modules"][mod]=audit
        print(mod,audit["status"],audit.get("rows",audit.get("decoded_images","")),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("Report saved:",args.output)
    return 1 if any(x["status"] in {"MISSING","ERROR","AUDITED_ISSUES","AUDITED_RIGHTS_AND_PROVENANCE_HOLD"} for x in result["modules"].values()) else 0

if __name__=="__main__":
    raise SystemExit(main())
