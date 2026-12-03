#!/usr/bin/env python3
"""Benchmarks for the Raon speech and vision endpoints on SageMaker.

    python tools/fetch_data.py                                   # once: open test sets -> bench/data/
    python tools/bench_audio.py --region us-east-2 --model speech stt --set zeroth
    python tools/bench_audio.py --region us-east-2 --model speech qa  --set openbookqa_ko
    python tools/bench_audio.py --region us-east-2 --model speech tts --set zeroth --limit 100
    python tools/bench_audio.py --region us-east-2 --model speechchat duplex --set commoneval_en
    python tools/bench_audio.py --region us-east-2 --model tts zeroshot --set librispeech --limit 100
    python tools/bench_audio.py --region us-east-2 --model vision classify --set cifar100

Tasks
  stt       speech-to-text; word error rate (English) or character error rate (Korean)
  qa        spoken multiple-choice questions (VoiceBench / KVoiceBench OpenBookQA); accuracy
  tts       text-to-speech; time to first audio, real-time factor, and with --judge the error rate
            of a Whisper transcript of the generated audio against the input text
  zeroshot  Raon-OpenTTS: speak a sentence in the voice of another utterance by the same speaker
  duplex    Raon-SpeechChat: spoken questions; when the model starts to answer and how fast it runs
  classify  Raon-VisionEncoder: zero-shot image classification

Every item is appended to an items file as it finishes, so an interrupted run resumes where it stopped.
Needs: boto3, numpy, soundfile, jiwer. --judge needs faster-whisper. classify needs pillow and pyarrow.
Optional: whisper-normalizer, for the usual English text normalization before scoring.
"""
import argparse
import base64
import io
import json
import os
import random
import re
import statistics
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "bench" / "data"
ENDPOINTS = {"speech": "raon-speech-9b", "axk2": "ax-k2-raon-speech-21b", "speechchat": "raon-speechchat-9b",
             "tts": "raon-opentts-1b", "tts-small": "raon-opentts-0-3b", "vision": "raon-vision-encoder"}
STT_PROMPT = "Transcribe the audio into text."


# ------------------------------------------------------------------ helpers

class Endpoint:
    def __init__(self, a):
        session = boto3.Session(profile_name=a.profile, region_name=a.region)
        self.rt = session.client("sagemaker-runtime", config=Config(read_timeout=180, retries={"max_attempts": 3, "mode": "standard"}))
        self.name = ENDPOINTS[a.model]

    def call(self, body, accept="application/json"):
        r = self.rt.invoke_endpoint(EndpointName=self.name, ContentType="application/json", Accept=accept,
                                    Body=json.dumps(body, ensure_ascii=False).encode("utf-8"))
        return r["Body"].read()

    def stream(self, body):
        """Yields (seconds since the request, bytes) for each chunk of a streamed response."""
        t0 = time.time()
        r = self.rt.invoke_endpoint_with_response_stream(
            EndpointName=self.name, ContentType="application/json", Accept="application/octet-stream",
            Body=json.dumps(body, ensure_ascii=False).encode("utf-8"))
        for event in r["Body"]:
            part = event.get("PayloadPart", {}).get("Bytes")
            if part:
                yield time.time() - t0, part


def manifest(name, limit):
    rows = [json.loads(x) for x in open(DATA / name / "manifest.jsonl", encoding="utf-8")]
    return rows[:limit] if limit else rows


def audio_b64(name, row):
    return base64.b64encode((DATA / name / row["wav"]).read_bytes()).decode()


def audio_message(b64, text=None):
    content = [{"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + b64}}]
    if text:
        content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def run_items(a, name, rows, work):
    """Run work(row) -> dict for every row not yet in the items file; returns all finished items."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items_path = out / f"{a.model}-{a.task}-{name}-items.jsonl"
    done = {}
    if items_path.exists():
        for line in open(items_path, encoding="utf-8"):
            rec = json.loads(line)
            if "error" not in rec:
                done[rec["id"]] = rec
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to run, concurrency {a.concurrency} -> {items_path}", flush=True)
    lock, t0, n = threading.Lock(), time.time(), [0]

    def one(row):
        try:
            rec = {"id": row["id"], **work(row)}
        except Exception as e:  # keep going; failed items are retried on the next run
            rec = {"id": row["id"], "error": f"{type(e).__name__}: {str(e)[:300]}"}
        with lock:
            with open(items_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if "error" not in rec:
                done[rec["id"]] = rec
            n[0] += 1
            if n[0] % 25 == 0 or n[0] == len(todo):
                print(f"  {n[0]}/{len(todo)}  {time.time() - t0:.0f}s" + (f"  last error: {rec['error']}" if "error" in rec else ""), flush=True)

    with ThreadPoolExecutor(a.concurrency) as pool:
        list(pool.map(one, todo))
    return [done[r["id"]] for r in rows if r["id"] in done], time.time() - t0, len(todo)


def finish(a, name, summary):
    summary = {"model": a.model, "endpoint": ENDPOINTS[a.model], "region": a.region, "task": a.task, "set": name,
               "when": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), **summary}
    path = Path(a.out) / f"{a.model}-{a.task}-{name}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("saved", path)


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))] if values else None


def is_korean(text):
    return any("가" <= ch <= "힣" for ch in text)


_english = None


def normalize(text):
    """Text as compared for error rates. English goes through Whisper's English normalizer when the
    whisper-normalizer package is installed (spelling variants, "mr" = "mister", numbers); otherwise, and
    for Korean, it is lower-cased with punctuation dropped. Korean numbers are left as the model wrote them."""
    global _english
    text = unicodedata.normalize("NFKC", text)
    if not is_korean(text):
        if _english is None:
            try:
                from whisper_normalizer.english import EnglishTextNormalizer
                _english = EnglishTextNormalizer()
            except ImportError:
                _english = False
        if _english:
            return _english(text)
    text = text.lower().replace("'", "")
    text = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in text)
    return " ".join(text.split())


def error_rates(pairs):
    """pairs of (reference, hypothesis) -> corpus WER and CER (CER ignores spaces, as is usual for Korean)."""
    import jiwer

    refs = [normalize(r) for r, _ in pairs]
    hyps = [normalize(h) for _, h in pairs]
    keep = [i for i, r in enumerate(refs) if r]
    refs, hyps = [refs[i] for i in keep], [hyps[i] for i in keep]
    return {"wer_pct": round(100 * jiwer.wer(refs, hyps), 2),
            "cer_pct": round(100 * jiwer.cer([r.replace(" ", "") for r in refs], [h.replace(" ", "") or " " for h in hyps]), 2)}


def chat_text(raw):
    return (json.loads(raw)["choices"][0]["message"].get("content") or "").strip()


# -------------------------------------------------------------------- tasks

def task_stt(a, ep):
    rows = manifest(a.set, a.limit)

    def work(row):
        t0 = time.time()
        hyp = chat_text(ep.call({"messages": audio_message(audio_b64(a.set, row), STT_PROMPT), "max_tokens": 512}))
        return {"ref": row["text"], "hyp": hyp, "audio_seconds": row["seconds"], "seconds": round(time.time() - t0, 3)}

    items, wall, ran = run_items(a, a.set, rows, work)
    audio = sum(i["audio_seconds"] for i in items)
    summary = {"n": len(items), "audio_minutes": round(audio / 60, 1), **error_rates([(i["ref"], i["hyp"]) for i in items]),
               "latency_s_median": round(statistics.median(i["seconds"] for i in items), 2),
               "latency_s_p95": round(pct([i["seconds"] for i in items], 0.95), 2),
               "concurrency": a.concurrency}
    if ran == len(rows):  # throughput is only meaningful for an uninterrupted run
        summary["audio_seconds_per_second"] = round(audio / wall, 1)
    finish(a, a.set, summary)


JAMO_NAMES = {"기역": "ㄱ", "니은": "ㄴ", "디귿": "ㄷ", "리을": "ㄹ"}


def pick_letter(answer, prompt, gold):
    """The option label a free-text answer settles on, or None. Labels are A-D (VoiceBench) or ㄱ-ㄹ (KVoiceBench)."""
    text = answer.strip()
    korean = gold in "ㄱㄴㄷㄹ"
    if korean:
        for name, jamo in JAMO_NAMES.items():
            text = text.replace(name, jamo)
    L = "ㄱㄴㄷㄹ" if korean else "A-D"
    edge = "" if korean else "(?![A-Za-z])"
    gap = r"[\s:*(\"']*"  # spaces, a colon, markdown bold, an opening bracket or quote
    for pat in (rf"(?:answer|정답|답){gap}(?:is|은|는)?{gap}([{L}]){edge}", rf"^{gap}([{L}])\)?(?:[.):,*\s]|$|입니다|번)",
                rf"(?:option|choice|보기|선택지){gap}([{L}]){edge}", rf"([{L}])\s*(?:번|입니다|가 정답|이 정답|이에요|예요)"):
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    options = dict(re.findall(rf"^([{L}])[.)]\s*(.+?)\s*$", prompt, flags=re.MULTILINE))
    hits = [k for k, v in options.items() if v and normalize(v) in normalize(text)]
    if len(hits) == 1:
        return hits[0]
    letters = set(re.findall(rf"([{L}])" if korean else r"(?<![A-Za-z])([A-D])(?![A-Za-z])", text))
    return letters.pop() if len(letters) == 1 else None


def task_qa(a, ep):
    rows = manifest(a.set, a.limit)

    def work(row):
        t0 = time.time()
        # The spoken audio carries the question, the options and the instruction; nothing is written.
        ans = chat_text(ep.call({"messages": audio_message(audio_b64(a.set, row)), "max_tokens": 256}))
        gold = row["answer"].strip().upper()
        return {"gold": gold, "pred": pick_letter(ans, row["text"], gold), "answer": ans,
                "seconds": round(time.time() - t0, 3)}

    items, _, _ = run_items(a, a.set, rows, work)
    prompts = {r["id"]: r["text"] for r in rows}
    for i in items:  # score from the saved answers, so a better extractor applies to finished runs too
        i["pred"] = pick_letter(i["answer"], prompts[i["id"]], i["gold"])
    correct = sum(i["pred"] == i["gold"] for i in items)
    answered = sum(i["pred"] is not None for i in items)
    finish(a, a.set, {"n": len(items), "accuracy_pct": round(100 * correct / len(items), 1),
                      # Answers that never name an option (cut off at max_tokens while still reasoning) count as wrong above.
                      "no_letter_found": len(items) - answered,
                      "accuracy_of_answered_pct": round(100 * correct / max(answered, 1), 1),
                      "latency_s_median": round(statistics.median(i["seconds"] for i in items), 2),
                      "concurrency": a.concurrency})


_whisper = None


def judge(wav_bytes, language):
    """Transcript of generated audio by Whisper large-v3 (faster-whisper, CPU)."""
    global _whisper
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel

    if _whisper is None:
        # WHISPER_MODEL may point at a local copy of Systran/faster-whisper-large-v3.
        _whisper = WhisperModel(os.environ.get("WHISPER_MODEL", "large-v3"), device="cpu", compute_type="int8")
    samples, rate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if rate != 16000:  # linear resampling is enough for a transcript
        x = np.linspace(0, len(samples) - 1, int(len(samples) * 16000 / rate))
        samples = np.interp(x, np.arange(len(samples)), samples).astype("float32")
    segments, _ = _whisper.transcribe(samples, language=language, beam_size=5)
    return " ".join(s.text.strip() for s in segments)


def pcm_to_wav(pcm, rate):
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def judge_missing(a, name, items, wav_dir, language):
    """Transcribe every generated WAV that has no transcript yet. Runs after the endpoint calls, on this machine,
    so the endpoint is not kept waiting and can already be deleted when this is re-run."""
    todo = [i for i in items if "heard" not in i and (wav_dir / f"{i['id']}.wav").exists()]
    if not todo:
        return
    print(f"transcribing {len(todo)} generated clips with Whisper large-v3", flush=True)
    items_path = Path(a.out) / f"{a.model}-{a.task}-{name}-items.jsonl"
    with open(items_path, "a", encoding="utf-8") as f:
        for n, i in enumerate(todo, 1):
            i["heard"] = judge((wav_dir / f"{i['id']}.wav").read_bytes(), language)
            f.write(json.dumps(i, ensure_ascii=False) + "\n")  # a later line for the same id replaces the earlier one
            if n % 25 == 0:
                print(f"  {n}/{len(todo)}", flush=True)


def score_tts(a, name, items, extra):
    lat = [i["seconds"] for i in items]
    summary = {"n": len(items), "audio_minutes": round(sum(i["audio_seconds"] for i in items) / 60, 1),
               "rtf_median": round(statistics.median(i["seconds"] / i["audio_seconds"] for i in items), 3),
               "latency_s_median": round(statistics.median(lat), 2), "latency_s_p95": round(pct(lat, 0.95), 2),
               "concurrency": a.concurrency, **extra}
    first = [i["first_audio_seconds"] for i in items if i.get("first_audio_seconds") is not None]
    if first:
        summary["first_audio_s_median"] = round(statistics.median(first), 2)
        summary["first_audio_s_p95"] = round(pct(first, 0.95), 2)
    if a.judge:
        summary["judge"] = "Whisper large-v3 transcript of the generated audio against the input text"
        summary.update(error_rates([(i["text"], i["heard"]) for i in items if "heard" in i]))
    finish(a, name, summary)


def task_tts(a, ep):
    rows = [r for r in manifest(a.set, 0) if 15 <= len(r["text"]) <= 200][:a.limit or None]
    lang = "ko" if is_korean(rows[0]["text"]) else "en"
    wav_dir = Path(a.out) / f"{a.model}-tts-{a.set}-wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    def work(row):
        text = row["text"] if lang == "ko" else row["text"].capitalize() + "."
        first, pcm = None, b""
        for t, part in ep.stream({"input": text, "stream": True, "response_format": "pcm"}):
            first = first if first is not None else t
            pcm += part
        total = t
        wav = pcm_to_wav(pcm, 24000)
        (wav_dir / f"{row['id']}.wav").write_bytes(wav)
        return {"text": text, "audio_seconds": round(len(pcm) / 2 / 24000, 2), "seconds": round(total, 3),
                "first_audio_seconds": round(first, 3)}

    items, _, _ = run_items(a, a.set, rows, work)
    if a.judge:
        judge_missing(a, a.set, items, wav_dir, lang)
    score_tts(a, a.set, items, {"language": lang, "streamed": True})


def task_zeroshot(a, ep):
    """Each target sentence is spoken in the voice of a different utterance by the same speaker."""
    rows = manifest(a.set, 0)
    by_speaker = {}
    for r in rows:
        by_speaker.setdefault(r["speaker"], []).append(r)
    pairs = []
    for group in by_speaker.values():
        refs = [r for r in group if 3 <= r["seconds"] <= 10]
        for target in group:
            ref = next((r for r in refs if r["id"] != target["id"]), None)
            if ref and 15 <= len(target["text"]) <= 200:
                pairs.append({"id": target["id"], "target": target, "ref": ref})
    pairs = pairs[:a.limit or None]
    wav_dir = Path(a.out) / f"{a.model}-zeroshot-{a.set}-wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    def work(pair):
        t0 = time.time()
        j = json.loads(ep.call({"text": pair["target"]["text"], "ref_audio": audio_b64(a.set, pair["ref"]),
                                "ref_text": pair["ref"]["text"], "response_format": "json"}))
        wav = base64.b64decode(j["audio"])
        (wav_dir / f"{pair['id']}.wav").write_bytes(wav)
        return {"text": pair["target"]["text"], "ref_id": pair["ref"]["id"], "audio_seconds": j["audio_seconds"],
                "seconds": round(time.time() - t0, 3), "server_seconds": j["processing_seconds"]}

    items, _, _ = run_items(a, a.set, pairs, work)
    if a.judge:
        judge_missing(a, a.set, items, wav_dir, "en")
    score_tts(a, a.set, items, {"language": "en", "streamed": False, "reference": "another utterance by the same speaker",
                                "server_rtf_median": round(statistics.median(i["server_seconds"] / i["audio_seconds"] for i in items), 3)})


BACKCHANNEL = "<|audio_output_backchannel|>"


def answer_start(events):
    """Seconds at which the model starts a real turn: the first text that is neither a backchannel marker
    nor the single word ("uh-huh", "right") that follows one. None when it only backchannels."""
    skipping, seen_word = False, False
    for t, piece in events:
        if BACKCHANNEL in piece:
            skipping, seen_word = True, False
            continue
        if skipping:
            if seen_word and piece.startswith(" "):
                skipping = False  # the second word after the marker begins here
            else:
                seen_word = seen_word or bool(piece.strip())
                continue
        if piece.strip():
            return t
    return None


def task_duplex(a, ep):
    rows = manifest(a.set, a.limit)
    wav_dir = Path(a.out) / f"{a.model}-duplex-{a.set}-wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    def work(row):
        t0 = time.time()
        j = json.loads(ep.call({"audio": audio_b64(a.set, row), "response_seconds": a.response_seconds}))
        (wav_dir / f"{row['id']}.wav").write_bytes(base64.b64decode(j["audio"]))
        start = answer_start(j["text_events"])
        return {"question": row["text"], "said": j["text"], "input_seconds": j["input_seconds"],
                "first_sound_seconds": j["first_speech_seconds"], "answer_start_seconds": start,
                "gap_seconds": None if start is None else round(start - j["input_seconds"], 2),
                "backchannels": sum(BACKCHANNEL in piece for _, piece in j["text_events"]),
                "audio_seconds": j["audio_seconds"], "processing_seconds": j["processing_seconds"], "rtf": j["rtf"],
                "seconds": round(time.time() - t0, 3), "text_events": j["text_events"]}

    items, _, _ = run_items(a, a.set, rows, work)
    timed = [i for i in items if "answer_start_seconds" in i]  # items from before this field existed are skipped
    spoke = [i for i in timed if i["answer_start_seconds"] is not None]
    gaps = [i["gap_seconds"] for i in spoke]
    finish(a, a.set, {
        "n": len(items), "timed": len(timed), "answered": len(spoke), "response_seconds_allowed": a.response_seconds,
        # Seconds from the end of the user's audio to the model's first real words (backchannels such as
        # "uh-huh" are not counted). Negative = it started its turn before the user had finished.
        "gap_s_median": round(statistics.median(gaps), 2) if gaps else None,
        "gap_s_p95": round(pct(gaps, 0.95), 2) if gaps else None,
        "started_before_user_finished": sum(g < 0 for g in gaps),
        "backchannels_per_question": round(statistics.mean(i["backchannels"] for i in timed), 2) if timed else None,
        # Processing time over audio time: above 1 the endpoint cannot keep up with a live conversation.
        "rtf_median": round(statistics.median(i["rtf"] for i in items), 3),
        "rtf_max": round(max(i["rtf"] for i in items), 3),
        "words_said_median": statistics.median(len(i["said"].replace(BACKCHANNEL, " ").split()) for i in items),
        "concurrency": a.concurrency})


def task_classify(a, ep):
    import numpy as np
    import pyarrow.parquet as pq

    rows = [json.loads(x) for x in open(DATA / a.set / "manifest.jsonl", encoding="utf-8")]
    random.Random(7).shuffle(rows)  # the sets are ordered by class
    rows = rows[:a.limit or None]
    classes = json.loads((DATA / a.set / "classes.json").read_text(encoding="utf-8"))
    table = pq.read_table(DATA / a.set / "images.parquet").to_pydict()
    images = dict(zip(table["id"], table["image"]))
    t0 = time.time()
    txt = np.array(json.loads(ep.call({"texts": [a.template.format(c.replace("_", " ")) for c in classes]}))["text_embeddings"])
    text_seconds = time.time() - t0
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    batch_rows = [{"id": b[0]["id"], "rows": b} for b in batches]

    def work(batch):
        t = time.time()
        j = json.loads(ep.call({"images": [base64.b64encode(images[r["id"]]).decode() for r in batch["rows"]]}))
        scores = np.array(j["image_embeddings"]) @ txt.T
        top5 = np.argsort(-scores, axis=1)[:, :5].tolist()
        return {"gold": [r["label"] for r in batch["rows"]], "top5": top5, "seconds": round(time.time() - t, 3),
                "server_seconds": j["processing_seconds"]}

    items, wall, ran = run_items(a, a.set, batch_rows, work)
    gold = [g for i in items for g in i["gold"]]
    top5 = [t for i in items for t in i["top5"]]
    summary = {"n": len(gold), "classes": len(classes), "prompt": a.template,
               "top1_pct": round(100 * sum(t[0] == g for t, g in zip(top5, gold)) / len(gold), 2),
               "top5_pct": round(100 * sum(g in t for t, g in zip(top5, gold)) / len(gold), 2),
               "batch": a.batch, "concurrency": a.concurrency, "text_embedding_seconds": round(text_seconds, 2),
               "server_images_per_second": round(sum(len(i["gold"]) for i in items) / sum(i["server_seconds"] for i in items), 1)}
    if ran == len(batch_rows):
        summary["images_per_second"] = round(len(gold) / wall, 1)
    finish(a, a.set, summary)


TASKS = {"stt": task_stt, "qa": task_qa, "tts": task_tts, "zeroshot": task_zeroshot, "duplex": task_duplex, "classify": task_classify}


def main():
    global DATA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile")
    ap.add_argument("--region", required=True)
    ap.add_argument("--model", choices=sorted(ENDPOINTS), required=True)
    ap.add_argument("--data", default=str(DATA), help="folder written by tools/fetch_data.py")
    ap.add_argument("--out", default=str(ROOT / "bench" / "results"))
    ap.add_argument("task", choices=sorted(TASKS))
    ap.add_argument("--set", required=True, help="folder under bench/data/")
    ap.add_argument("--limit", type=int, default=0, help="first N items (0 = all)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--judge", action="store_true", help="tts/zeroshot: transcribe the output with Whisper large-v3 and score it")
    ap.add_argument("--response-seconds", type=float, default=10.0, help="duplex: silence after the question for the answer")
    ap.add_argument("--batch", type=int, default=50, help="classify: images per request")
    ap.add_argument("--template", default="a photo of a {}", help="classify: text prompt per class")
    a = ap.parse_args()
    DATA = Path(a.data)
    TASKS[a.task](a, Endpoint(a))


if __name__ == "__main__":
    main()
