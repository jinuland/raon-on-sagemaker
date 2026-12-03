#!/usr/bin/env python3
"""Call a Raon endpoint on SageMaker: one plain request, one streamed, one with a tool.

    python examples/invoke.py --region us-east-2 --model mini
    python examples/invoke.py --region us-west-2 --model nano --profile my-profile

The request body is the OpenAI chat-completions format; SageMaker passes it to the container unchanged.
"""
import argparse
import json

import boto3

ENDPOINTS = {"nano": ("raon-1-nano", "Raon-1-nano"), "mini": ("raon-1-mini", "Raon-1-mini")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile")
    ap.add_argument("--region", required=True)
    ap.add_argument("--model", choices=sorted(ENDPOINTS), default="nano")
    a = ap.parse_args()
    endpoint, served = ENDPOINTS[a.model]
    rt = boto3.Session(profile_name=a.profile, region_name=a.region).client("sagemaker-runtime")

    # 1. Plain request. InvokeEndpoint waits up to 60 seconds for the whole answer.
    body = {
        "model": served,
        "messages": [{"role": "user", "content": "환불 규정을 묻는 고객에게 보낼 답장을 세 문장으로 써줘. 환불은 구매 후 7일 이내만 가능해."}],
        "max_tokens": 600,
        "temperature": 0.1,       # general chat: 0.1 with presence_penalty 1.5
        "presence_penalty": 1.5,  # code and agents: temperature 1.0, presence_penalty 0
    }
    r = rt.invoke_endpoint(EndpointName=endpoint, ContentType="application/json", Accept="application/json",
                           Body=json.dumps(body, ensure_ascii=False).encode("utf-8"))
    msg = json.loads(r["Body"].read())["choices"][0]["message"]
    print("thinking:", (msg.get("reasoning") or "").strip()[:200])
    print("answer  :", msg["content"].strip())

    # 2. Streamed request. Use this for long answers: tokens arrive as they are generated,
    #    and the call is not bound by the 60-second limit.
    body.update(stream=True, messages=[{"role": "user", "content": "한국의 사계절을 다섯 문장으로 소개해줘."}])
    r = rt.invoke_endpoint_with_response_stream(EndpointName=endpoint, ContentType="application/json",
                                                Accept="text/event-stream",
                                                Body=json.dumps(body, ensure_ascii=False).encode("utf-8"))
    print("\nstream  : ", end="", flush=True)
    buf = b""
    for event in r["Body"]:
        buf += event.get("PayloadPart", {}).get("Bytes", b"")
        while b"\n\n" in buf:  # server-sent events, one JSON chunk per "data:" line
            line, buf = buf.split(b"\n\n", 1)
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            for choice in json.loads(line[5:]).get("choices", []):
                print(choice.get("delta", {}).get("content") or "", end="", flush=True)
    print()

    # 3. Tool calling. The model returns the function name and arguments; your code runs the function.
    body = {
        "model": served,
        "messages": [{"role": "user", "content": "주문번호 A-20391 배송 어디쯤 왔는지 확인해줘."}],
        "tools": [{"type": "function", "function": {
            "name": "get_order_status", "description": "주문 번호로 배송 상태를 조회한다",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}],
        "tool_choice": "auto", "max_tokens": 300, "temperature": 0.1,
    }
    r = rt.invoke_endpoint(EndpointName=endpoint, ContentType="application/json", Accept="application/json",
                           Body=json.dumps(body, ensure_ascii=False).encode("utf-8"))
    for call in json.loads(r["Body"].read())["choices"][0]["message"].get("tool_calls") or []:
        print("\ntool call:", call["function"]["name"], call["function"]["arguments"])


if __name__ == "__main__":
    main()
