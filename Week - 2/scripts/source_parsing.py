#!/usr/bin/env python3
"""Source-format parsing shared by the data preparation script."""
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

