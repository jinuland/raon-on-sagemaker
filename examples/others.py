#!/usr/bin/env python3
"""Call the other Raon endpoints on SageMaker.

    python examples/others.py --region us-east-2 --model speechchat   # Raon-SpeechChat-9B, full-duplex conversation
    python examples/others.py --region us-east-2 --model tts          # Raon-OpenTTS-1B   (tts-small: 0.3B)
    python examples/others.py --region us-east-2 --model vision       # Raon-VisionEncoder
"""
import argparse
import base64
import io
import json
from pathlib import Path

import boto3

SAMPLES = Path(__file__).resolve().parent / "samples"
ENDPOINTS = {"speechchat": "raon-speechchat-9b", "tts": "raon-opentts-1b", "tts-small": "raon-opentts-0-3b",
             "vision": "raon-vision-encoder"}


def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile")
    ap.add_argument("--region", required=True)
    ap.add_argument("--model", choices=sorted(ENDPOINTS), required=True)
    ap.add_argument("--image", action="append", help="vision: image files to compare with the texts")
    a = ap.parse_args()
    rt = boto3.Session(profile_name=a.profile, region_name=a.region).client("sagemaker-runtime")
    out = Path("out")
    out.mkdir(exist_ok=True)

    def call(body, accept="application/json"):
        r = rt.invoke_endpoint(EndpointName=ENDPOINTS[a.model], ContentType="application/json", Accept=accept,
                               Body=json.dumps(body, ensure_ascii=False).encode("utf-8"))
        return r["Body"].read()

    if a.model == "speechchat":
        # The model listens and speaks at the same time. Send what the user said; `response_seconds` of silence
        # is added after it so the model can finish its turn. The answer is the assistant's side of the call.
        j = json.loads(call({"audio": b64(SAMPLES / "question_en.wav"), "response_seconds": 8,
                             "system_prompt": "You are engaging in real-time conversation."}))
        (out / "speechchat-answer.wav").write_bytes(base64.b64decode(j["audio"]))
        print("said    :", j["text"])
        print(f"timing  : user spoke {j['input_seconds']}s, model started at {j['first_speech_seconds']}s, "
              f"real-time factor {j['rtf']} (below 1 keeps up with a live call)")
        print("audio   -> out/speechchat-answer.wav")

    elif a.model in ("tts", "tts-small"):
        # Zero-shot English text-to-speech: `text` is spoken in the voice of `ref_audio`, whose words are `ref_text`.
        wav = call({"text": "Your order has shipped and should arrive tomorrow morning.",
                    "ref_audio": b64(SAMPLES / "en.wav"), "ref_text": (SAMPLES / "en.txt").read_text().strip()}, "audio/wav")
        (out / f"{a.model}.wav").write_bytes(wav)
        print(f"audio   -> out/{a.model}.wav (16 kHz)")

    else:
        # Image and text embeddings in one space. With both in a request, `probs` ranks the texts for each image.
        texts = ["a photo of a cat", "a photo of a dog", "a chart", "a screenshot of a game"]
        if a.image:
            images = [b64(p) for p in a.image]
        else:  # no file given: a plain red square
            from PIL import Image
            buf = io.BytesIO()
            Image.new("RGB", (224, 224), (220, 30, 30)).save(buf, "PNG")
            images, texts = [base64.b64encode(buf.getvalue()).decode()], ["a red square", "a blue square", "a photo of a cat"]
        j = json.loads(call({"images": images, "texts": texts}))
        for i, probs in enumerate(j["probs"]):
            print(f"image {i}:", ", ".join(f"{t} {p:.2f}" for t, p in zip(texts, probs)))
        print("embedding size:", len(j["image_embeddings"][0]))


if __name__ == "__main__":
    main()
