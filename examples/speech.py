#!/usr/bin/env python3
"""Call a Raon speech language model on SageMaker: Raon-Speech-9B (--model speech) or A.X-K2 Raon-Speech (--model axk2).

    python examples/speech.py --region us-east-2 --model speech

One endpoint, two request shapes. The container routes on the body:
    {"input": ...}     text-to-speech       (OpenAI /v1/audio/speech)      -> audio/wav
    {"messages": ...}  everything with text out (OpenAI /v1/chat/completions) -> JSON
"""
import argparse
import base64
import json
from pathlib import Path

import boto3

SAMPLES = Path(__file__).resolve().parent / "samples"
ENDPOINTS = {"speech": "raon-speech-9b", "axk2": "ax-k2-raon-speech-21b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile")
    ap.add_argument("--region", required=True)
    ap.add_argument("--model", choices=sorted(ENDPOINTS), default="speech")
    a = ap.parse_args()
    rt = boto3.Session(profile_name=a.profile, region_name=a.region).client("sagemaker-runtime")
    out = Path("out")
    out.mkdir(exist_ok=True)

    def call(body, accept="application/json"):
        r = rt.invoke_endpoint(EndpointName=ENDPOINTS[a.model], ContentType="application/json", Accept=accept,
                               Body=json.dumps(body, ensure_ascii=False).encode("utf-8"))
        return r["Body"].read()

    def audio(path):
        return {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode()}}

    def answer(content):
        return json.loads(call({"messages": [{"role": "user", "content": content}], "max_tokens": 256}))["choices"][0]["message"]["content"]

    # 1. Text to speech (Korean or English). The answer is a 24 kHz WAV.
    (out / "tts.wav").write_bytes(call({"input": "안녕하세요. 주문하신 상품은 내일 오전에 도착할 예정입니다.", "response_format": "wav"}, "audio/wav"))
    print("text to speech      -> out/tts.wav")

    # 2. The same, in the voice of a reference clip (voice cloning). Request shape from KRAFTON's model card;
    #    this call was not part of the December 2026 verification run.
    ref = "data:audio/wav;base64," + base64.b64encode((SAMPLES / "ko.wav").read_bytes()).decode()
    (out / "tts-cloned.wav").write_bytes(call({"input": "이 문장은 참조 음성의 목소리로 읽습니다.", "ref_audio": ref, "response_format": "wav"}, "audio/wav"))
    print("voice cloning       -> out/tts-cloned.wav")

    # 3. Speech to text: audio plus a written instruction.
    print("speech to text      :", answer([audio(SAMPLES / "ko.wav"), {"type": "text", "text": "Transcribe the audio into text."}]))

    # 4. A spoken question, nothing written. The model answers in text.
    print("spoken question     :", answer([audio(SAMPLES / "question_en.wav")]))

    # 5. Audio as context plus a written question.
    print("question about audio:", answer([audio(SAMPLES / "en.wav"), {"type": "text", "text": "What does the speaker want? Answer in one sentence."}]))

    # 6. Streaming text to speech: raw 16-bit PCM at 24 kHz arrives while it is generated.
    r = rt.invoke_endpoint_with_response_stream(
        EndpointName=ENDPOINTS[a.model], ContentType="application/json", Accept="application/octet-stream",
        Body=json.dumps({"input": "Streaming lets playback start before the sentence is finished.", "stream": True, "response_format": "pcm"}).encode())
    pcm = b"".join(e["PayloadPart"]["Bytes"] for e in r["Body"] if "PayloadPart" in e)
    (out / "tts-stream.pcm").write_bytes(pcm)
    print(f"streamed speech     -> out/tts-stream.pcm ({len(pcm) / 2 / 24000:.1f}s; play with: ffplay -f s16le -ar 24000 -ac 1 out/tts-stream.pcm)")


if __name__ == "__main__":
    main()
