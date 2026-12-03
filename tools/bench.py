#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["boto3>=1.43"]
# ///
"""Benchmark a Raon endpoint that is already InService on SageMaker.

    uv run tools/bench.py --region us-west-2 --model nano perf
    uv run tools/bench.py --region us-east-2 --model mini click --effort low --sample 300

perf   serving numbers: time to first token, single-stream speed, a concurrency sweep, long-input latency
click  Korean knowledge accuracy on CLIcK (1,995 multiple-choice questions).
       nano: --thinking on|off. mini: --effort none|low|medium|high|xhigh|max. --max-tokens N caps thinking plus answer.
       --sample N runs a fixed random subset. With long thinking, hard questions can use thousands of tokens each.

Results are printed and saved under bench/results/. Requests go through InvokeEndpoint, so every
number includes the SageMaker round trip from wherever this script runs.
"""
import argparse
import json
import random
import re
import statistics
import threading
import time
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
CACHE = ROOT / ".cache"

ENDPOINTS = {"nano": ("raon-1-nano", "Raon-1-nano"), "mini": ("raon-1-mini", "Raon-1-mini")}

FILLER = ("AWS Marketplace에 머신러닝 모델을 등재하려면 먼저 판매자로 등록해야 한다. 유료 상품이면 세금과 은행 정보를 제출한다. "
          "그다음 추론 코드를 도커 이미지로 만들어 Amazon ECR에 올린다. 이 이미지는 배포될 때 네트워크가 차단되므로 외부 호출 없이 동작해야 한다. "
          "모델 가중치는 이미지에 넣거나 압축해서 S3에 따로 둘 수 있다. 이후 SageMaker에서 모델 패키지 리소스를 만들고 검증을 거친다. ")


def pct(values, p):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))] if s else None


class Endpoint:
    def __init__(self, profile, region, model):
        self.name, self.served = ENDPOINTS[model]
        cfg = Config(max_pool_connections=300, connect_timeout=10, read_timeout=120, retries={"max_attempts": 2})
        self.rt = boto3.Session(profile_name=profile, region_name=region).client("sagemaker-runtime", config=cfg)

    def chat(self, content, **kw):
        payload = {"model": self.served, "messages": [{"role": "user", "content": content}], **kw}
        t0 = time.perf_counter()
        r = self.rt.invoke_endpoint(EndpointName=self.name, ContentType="application/json", Accept="application/json",
                                    Body=json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        j = json.loads(r["Body"].read())
        return j, time.perf_counter() - t0

    def stream_full(self, content, **kw):
        """Streamed request. Streaming is not bound by InvokeEndpoint's 60-second limit, so long answers survive."""
        payload = {"model": self.served, "messages": [{"role": "user", "content": content}],
                   "stream": True, "stream_options": {"include_usage": True}, **kw}
        t0 = time.perf_counter()
        r = self.rt.invoke_endpoint_with_response_stream(
            EndpointName=self.name, ContentType="application/json", Accept="text/event-stream",
            Body=json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        buf, ttft, usage, finish, text, think_tail, think_chars = b"", None, None, None, [], "", 0
        for ev in r["Body"]:
            part = ev.get("PayloadPart", {}).get("Bytes")
            if not part:
                continue
            buf += part
            while b"\n\n" in buf:
                line, buf = buf.split(b"\n\n", 1)
                line = line.strip()
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                j = json.loads(line[5:])
                if j.get("usage"):
                    usage = j["usage"]
                for ch in j.get("choices", []):
                    d = ch.get("delta", {})
                    if ttft is None and (d.get("content") or d.get("reasoning") or d.get("reasoning_content")):
                        ttft = time.perf_counter() - t0
                    if d.get("content"):
                        text.append(d["content"])
                    think = d.get("reasoning") or d.get("reasoning_content")
                    if think:
                        think_chars += len(think)
                        think_tail = (think_tail + think)[-500:]
                    finish = ch.get("finish_reason") or finish
        return {"ttft": ttft, "seconds": time.perf_counter() - t0, "content": "".join(text), "finish": finish,
                "completion_tokens": (usage or {}).get("completion_tokens"),
                "reasoning_chars": think_chars, "reasoning_tail": think_tail}

    def stream(self, content, **kw):
        """Returns (seconds to first token, total seconds, completion tokens)."""
        r = self.stream_full(content, **kw)
        return r["ttft"], r["seconds"], r["completion_tokens"]


# --------------------------------------------------------------------- perf

def perf(ep, levels, out_tokens):
    res = {"endpoint": ep.name, "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    fixed = {"max_tokens": out_tokens, "ignore_eos": True, "temperature": 0.7}
    ep.chat("준비 운동이야. 한 문장으로 인사해줘.", max_tokens=32)  # warm-up; the first request compiles kernels

    print("== single stream, streaming (8 requests) ==")
    rows = [ep.stream(f"{i}번째 요청이야. 한국의 사계절을 자세히 설명해줘.", **fixed) for i in range(8)]
    ttft = [r[0] for r in rows if r[0] is not None]
    speed = [r[2] / (r[1] - r[0]) for r in rows if r[0] is not None and r[2]]
    res["single"] = {"ttft_s_median": round(statistics.median(ttft), 3), "ttft_s_max": round(max(ttft), 3),
                     "decode_tok_s_median": round(statistics.median(speed), 1), "out_tokens": rows[0][2]}
    print(f"  time to first token: median {res['single']['ttft_s_median']}s, max {res['single']['ttft_s_max']}s")
    print(f"  decode speed: median {res['single']['decode_tok_s_median']} tok/s ({rows[0][2]} tokens per request)")

    print(f"== concurrency sweep ({out_tokens} output tokens per request, forced) ==")
    print("  conc  reqs  ok   agg tok/s  per-req tok/s  p50 s   p95 s")
    res["sweep"] = []
    for c in levels:
        n = max(8, 3 * c)

        def one(i):
            try:
                j, dt = ep.chat(f"{i}번 고객을 위한 여행 일정을 아주 자세히 짜줘.", **fixed)
                return j["usage"]["completion_tokens"], dt, None
            except Exception as e:  # noqa: BLE001 - a failed request is a data point
                return 0, 0.0, f"{type(e).__name__}: {str(e)[:120]}"

        t0 = time.perf_counter()
        with ThreadPoolExecutor(c) as pool:
            out = list(pool.map(one, range(n)))
        wall = time.perf_counter() - t0
        ok = [o for o in out if o[2] is None]
        lat = [o[1] for o in ok]
        toks = sum(o[0] for o in ok)
        row = {"concurrency": c, "requests": n, "ok": len(ok), "agg_tok_s": round(toks / wall, 1),
               "per_req_tok_s": round(statistics.median(o[0] / o[1] for o in ok), 1) if ok else None,
               "p50_s": round(pct(lat, 50), 2) if lat else None, "p95_s": round(pct(lat, 95), 2) if lat else None,
               "errors": sorted({o[2] for o in out if o[2]})[:3]}
        res["sweep"].append(row)
        print(f"  {c:4d}  {n:4d}  {len(ok):3d}  {row['agg_tok_s']:9}  {row['per_req_tok_s']!s:>13}  {row['p50_s']!s:>5}  {row['p95_s']!s:>6}"
              + (f"  errors: {row['errors']}" if row["errors"] else ""))

    print("== long input (8 output tokens; latency is mostly reading the prompt) ==")
    j, _ = ep.chat(FILLER * 4 + "\n\n위 글을 한 단어로 요약해.", max_tokens=8)
    chars_per_token = len(FILLER * 4) / j["usage"]["prompt_tokens"]
    res["long_input"] = []
    for target in (1000, 4000, 16000, 32000, 60000):
        body = (FILLER * (int(target * chars_per_token / len(FILLER)) + 1))[: int(target * chars_per_token)]
        try:
            # A unique first line keeps the prefix cache from answering for us.
            j, dt = ep.chat(f"문서 번호 {uuid.uuid4().hex}\n{body}\n\n위 글을 한 단어로 요약해.", max_tokens=8)
            row = {"prompt_tokens": j["usage"]["prompt_tokens"], "seconds": round(dt, 2),
                   "prompt_tok_s": round(j["usage"]["prompt_tokens"] / dt)}
        except Exception as e:  # noqa: BLE001
            row = {"target_tokens": target, "error": f"{type(e).__name__}: {str(e)[:160]}"}
        res["long_input"].append(row)
        print("  " + json.dumps(row, ensure_ascii=False))
    return res


# -------------------------------------------------------------------- click

def load_click():
    path = CACHE / "click.jsonl"
    if path.exists():
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    rows, offset = [], 0
    while True:
        url = ("https://datasets-server.huggingface.co/rows?dataset=" + urllib.parse.quote("EunsuKim/CLIcK", safe="")
               + f"&config=default&split=train&offset={offset}&length=100")
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=40) as r:
                    d = json.load(r)
                break
            except Exception:  # noqa: BLE001 - the dataset server rate-limits; back off and retry
                time.sleep(3 * (attempt + 1))
        else:
            raise SystemExit("could not download CLIcK")
        rows += [x["row"] for x in d["rows"]]
        offset += 100
        if offset >= d["num_rows_total"]:
            break
    CACHE.mkdir(exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return rows


def click(ep, a):
    """a: parsed args. Every finished question is appended to an items file, so a run can be resumed."""
    rows = load_click()
    if a.only:
        rows = [r for r in rows if any(r["id"].startswith(x) for x in a.only.split(","))]
    if a.sample:  # the same random questions every time, spread over all groups
        rows = sorted(random.Random(7).sample(rows, a.sample), key=lambda r: r["id"])
    if a.limit:
        rows = rows[: a.limit]
    letters = "ABCDE"
    RESULTS.mkdir(parents=True, exist_ok=True)
    items_path = Path(a.items) if a.items else RESULTS / f"{a.model}-click-items-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.jsonl"
    done = {}
    if items_path.exists():
        for line in items_path.read_text(encoding="utf-8").splitlines():
            o = json.loads(line)
            if "error" not in o:
                done[o["id"]] = o
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} questions, {len(done)} already done, {len(todo)} to run -> {items_path}", flush=True)
    sampling = {"max_tokens": a.max_tokens, "temperature": a.temperature}
    if a.presence_penalty is not None:
        sampling["presence_penalty"] = a.presence_penalty
    # nano has an on/off switch for thinking. mini also takes reasoning_effort (none, low, medium, high, xhigh, max).
    # vLLM can also close the thinking block after a token budget; the model then answers with what it has so far.
    if a.effort:
        sampling["reasoning_effort"] = a.effort
    if a.thinking == "off":
        sampling["chat_template_kwargs"] = {"enable_thinking": False}
    if a.thinking_budget:
        sampling["thinking_token_budget"] = a.thinking_budget
    lock = threading.Lock()
    counter = [0]

    def one(row):
        choices = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(row["choices"]))
        prompt = ((row["paragraph"].strip() + "\n\n") if row["paragraph"].strip() else "") + row["question"].strip() \
            + f"\n\n{choices}\n\n위 보기 중 정답 하나를 고르고, 마지막 줄에 \"정답: X\" 형식으로 알파벳 하나만 적어라."
        gold = letters[row["choices"].index(row["answer"])] if row["answer"] in row["choices"] else None
        r, err = None, None
        for attempt in range(3):
            try:
                r = ep.stream_full(prompt, **sampling)
                break
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:160]}"
                time.sleep(2 * (attempt + 1))
        if r is None:
            o = {"id": row["id"], "gold": gold, "pred": None, "error": err}
        else:
            text = r["content"]
            found = re.findall(r"정답\s*[:：]\s*\(?\s*([A-E])", text)
            pred = found[-1] if found else None
            if pred is None:
                tail = re.findall(r"\b([A-E])\b", text[-40:])
                pred = tail[-1] if tail else None
            o = {"id": row["id"], "gold": gold, "pred": pred, "finish": r["finish"], "tokens": r["completion_tokens"] or 0,
                 "seconds": round(r["seconds"], 1), "reasoning_chars": r["reasoning_chars"], "answer_tail": text[-160:]}
            if r["finish"] == "length":
                o["reasoning_tail"] = r["reasoning_tail"]
        with lock:
            with items_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
            counter[0] += 1
            if counter[0] % 100 == 0:
                print(f"  {counter[0]}/{len(todo)} done, {time.strftime('%H:%M:%S', time.gmtime())} UTC", flush=True)
        return o

    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.concurrency) as pool:
        new = list(pool.map(one, todo))
    wall = time.perf_counter() - t0
    out = list(done.values()) + new
    return summarize_click(ep.name, out, wall, a)


def summarize_click(endpoint, out, wall, a):
    scored = [o for o in out if o["gold"]]
    correct = sum(o["pred"] == o["gold"] for o in scored)
    answered = [o for o in scored if o["pred"] is not None]
    toks = sorted(o["tokens"] for o in out if "tokens" in o)
    by_cat = {}
    for o in scored:
        cat = re.sub(r"_?\d+$", "", o["id"].rsplit("_", 1)[0])  # CSAT_geography_06 -> CSAT_geography
        c = by_cat.setdefault(cat, [0, 0, 0])
        c[0] += o["pred"] == o["gold"]
        c[1] += 1
        c[2] += o.get("finish") == "length"
    res = {"endpoint": endpoint, "benchmark": "CLIcK", "questions": len(scored), "correct": correct,
           "accuracy_pct": round(100 * correct / len(scored), 1) if scored else None,
           "answered": len(answered),
           "accuracy_of_answered_pct": round(100 * correct / len(answered), 1) if answered else None,
           "truncated_at_max_tokens": sum(o.get("finish") == "length" for o in out),
           "request_errors": sum("error" in o for o in out),
           "completion_tokens": {"mean": round(statistics.mean(toks), 1) if toks else None, "p50": pct(toks, 50),
                                 "p90": pct(toks, 90), "p99": pct(toks, 99), "max": toks[-1] if toks else None},
           "minutes_this_run": round(wall / 60, 1), "concurrency": a.concurrency,
           "settings": (f"thinking {a.thinking}, reasoning_effort {a.effort or 'default'}, thinking_budget {a.thinking_budget or 'none'}, temperature {a.temperature}, "
                        f"presence_penalty {a.presence_penalty}, max_tokens {a.max_tokens}, "
                        "own prompt (letter choices, '정답: X')"),
           "by_group": {k: {"n": v[1], "accuracy_pct": round(100 * v[0] / v[1], 1), "truncated": v[2]}
                        for k, v in sorted(by_cat.items())}}
    print(json.dumps({k: v for k, v in res.items() if k != "by_group"}, ensure_ascii=False, indent=2))
    print("  group                 n   acc%  truncated")
    for k, v in res["by_group"].items():
        print(f"  {k:20s} {v['n']:4d}  {v['accuracy_pct']:5.1f}  {v['truncated']:4d}")
    return res


def main():
    global RESULTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile")
    ap.add_argument("--region", required=True)
    ap.add_argument("--model", choices=sorted(ENDPOINTS), default="nano")
    ap.add_argument("--out", default=str(RESULTS), help="folder for result files")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("perf")
    p.add_argument("--levels", default="1,4,8,16,32,64")
    p.add_argument("--out-tokens", type=int, default=256)
    q = sub.add_parser("click")
    q.add_argument("--concurrency", type=int, default=16)
    q.add_argument("--limit", type=int, default=0, help="only the first N questions")
    q.add_argument("--only", default="", help="comma-separated id prefixes, e.g. CSAT_geography,PSE_history")
    q.add_argument("--max-tokens", type=int, default=16384, help="thinking plus answer")
    q.add_argument("--temperature", type=float, default=0.7, help="model card: 0.7 for knowledge benchmarks")
    q.add_argument("--presence-penalty", type=float, default=None)
    q.add_argument("--thinking", choices=["on", "off"], default="on")
    q.add_argument("--effort", default="", choices=["", "none", "low", "medium", "high", "xhigh", "max"],
                   help="mini only: reasoning effort (default: the model's own default, high)")
    q.add_argument("--sample", type=int, default=0, help="a fixed random sample of N questions")
    q.add_argument("--thinking-budget", type=int, default=0, help="close the thinking block after this many tokens")
    q.add_argument("--items", default="", help="per-question results file; pass an existing one to resume")
    a = ap.parse_args()
    RESULTS = Path(a.out)
    ep = Endpoint(a.profile, a.region, a.model)
    if a.cmd == "perf":
        res = perf(ep, [int(x) for x in a.levels.split(",")], a.out_tokens)
    else:
        res = click(ep, a)
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"-{a.effort}" if getattr(a, "effort", "") else ""
    out = RESULTS / f"{a.model}-{a.cmd}{tag}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
