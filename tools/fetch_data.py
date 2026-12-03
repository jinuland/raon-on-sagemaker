#!/usr/bin/env python3
"""Download the open benchmark sets and unpack them into bench/data/<set>/ as 16-bit WAV plus manifest.jsonl.

    python tools/fetch_data.py              # every set
    python tools/fetch_data.py zeroth       # one set

Needs: numpy, pyarrow, soundfile, pillow (image sets), and curl.

Sets (license): LibriSpeech test-clean (CC BY 4.0), Zeroth-Korean test (CC BY 4.0),
VoiceBench openbookqa / commoneval (Apache 2.0), KVoiceBench openbookqa (Apache 2.0),
CIFAR-100 test, Oxford-IIIT Pet test (CC BY-SA 4.0).
"""
import io
import json
import random
import subprocess
import sys
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

DATA = Path(__file__).resolve().parent.parent / "bench" / "data"
SETS = {
    # name: (dataset, config, split, text column, answer column, how many, seed)
    "librispeech": ("openslr/librispeech_asr", "clean", "test", "text", None, 300, 7),
    "zeroth": ("kresnik/zeroth_korean", "default", "test", "text", None, 457, 7),
    "openbookqa_en": ("hlt-lab/voicebench", "openbookqa", "test", "prompt", "reference", 10000, 7),
    "openbookqa_ko": ("KRAFTON/KVoiceBench", "openbookqa-test", "test", "transcription", "answer", 10000, 7),
    "commoneval_en": ("hlt-lab/voicebench", "commoneval", "test", "prompt", None, 60, 7),
}

# Image classification sets for the vision encoder: (dataset, config, split, image column, label column)
IMAGE_SETS = {
    "cifar100": ("uoft-cs/cifar100", "cifar100", "test", "img", "fine_label"),
    "pets": ("timm/oxford-iiit-pet", "default", "test", "image", "label"),      # CC BY-SA 4.0
}


def get(url, dest):
    """Download with resume, and accept the file only when it opens as Parquet (a cut connection leaves a stub)."""
    for attempt in range(6):
        if dest.exists():
            try:
                pq.ParquetFile(dest)
                return
            except Exception:
                pass
        print(f"  downloading {url} (attempt {attempt + 1})", flush=True)
        subprocess.run(["curl", "-sL", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o", str(dest), url], check=False)
    raise SystemExit(f"could not download {url}")


def main(only):
    for name, (ds, cfg, split, text_col, ans_col, limit, seed) in SETS.items():
        if only and name not in only:
            continue
        out = DATA / name
        if (out / "manifest.jsonl").exists():
            print(name, "already unpacked")
            continue
        out.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{ds}/parquet/{cfg}/{split}", timeout=60) as r:
            urls = json.load(r)
        rows = []
        for i, url in enumerate(urls):
            pfile = out / f"_{i}.parquet"
            get(url, pfile)
            t = pq.read_table(pfile)
            print(f"  {name}: {t.num_rows} rows, columns {t.column_names}", flush=True)
            rows += t.to_pylist()
            pfile.unlink()
        random.Random(seed).shuffle(rows)
        rows = rows[:limit]
        with open(out / "manifest.tmp", "w", encoding="utf-8") as mf:
            for i, row in enumerate(rows):
                audio = row["audio"]
                samples, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
                if samples.ndim > 1:
                    samples = samples.mean(axis=1)
                rid = str(row.get("id") or f"{name}-{i:04d}")
                sf.write(out / f"{rid}.wav", samples, rate, subtype="PCM_16")
                rec = {"id": rid, "wav": f"{rid}.wav", "seconds": round(len(samples) / rate, 2), "text": row[text_col]}
                if ans_col:
                    rec["answer"] = row[ans_col]
                if row.get("speaker_id") is not None:
                    rec["speaker"] = str(row["speaker_id"])
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        (out / "manifest.tmp").rename(out / "manifest.jsonl")  # only a finished set gets a manifest
        total = sum(json.loads(x)["seconds"] for x in open(out / "manifest.jsonl", encoding="utf-8"))
        print(f"{name}: {len(rows)} items, {total / 60:.1f} minutes of audio")

    for name, (ds, cfg, split, img_col, label_col) in IMAGE_SETS.items():
        if only and name not in only:
            continue
        out = DATA / name
        if (out / "manifest.jsonl").exists():
            print(name, "already unpacked")
            continue
        out.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{ds}/parquet/{cfg}/{split}", timeout=60) as r:
            urls = json.load(r)
        ids, blobs, labels, classes = [], [], [], None
        for i, url in enumerate(urls):
            pfile = out / f"_{i}.parquet"
            get(url, pfile)
            t = pq.read_table(pfile, columns=[img_col, label_col])
            if classes is None:  # class names live in the Hugging Face schema metadata
                features = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]
                classes = features[label_col]["names"]
            for row in t.to_pylist():
                ids.append(f"{name}-{len(ids):05d}")
                blobs.append(row[img_col]["bytes"])
                labels.append(row[label_col])
            pfile.unlink()
        pq.write_table(pa.table({"id": ids, "image": blobs}), out / "images.parquet")
        (out / "classes.json").write_text(json.dumps(classes, ensure_ascii=False), encoding="utf-8")
        with open(out / "manifest.tmp", "w", encoding="utf-8") as mf:
            for rid, label in zip(ids, labels):
                mf.write(json.dumps({"id": rid, "label": label}) + "\n")
        (out / "manifest.tmp").rename(out / "manifest.jsonl")
        print(f"{name}: {len(ids)} images, {len(classes)} classes")


if __name__ == "__main__":
    main(sys.argv[1:])
