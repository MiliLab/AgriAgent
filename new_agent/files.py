"""Small, portable readers shared by the inference and evaluation commands."""

import hashlib
import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parent.parent / "config"


def config(name):
    return json.loads((CONFIG / name).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def indexed(records, key):
    result = {}
    for row in records:
        value = row[key]
        if not value or value in result:
            raise ValueError(f"Missing or duplicate {key}: {value!r}")
        result[value] = row
    return result


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


def write_rows(path, records):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in records:
            write_row(stream, row)
