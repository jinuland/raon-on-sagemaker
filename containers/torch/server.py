"""SageMaker inference server for the Raon models that run on KRAFTON's PyTorch code.

GET /ping answers 200 once the model is on the GPU. POST /invocations takes a JSON body.
RAON_HANDLER selects what is served:

duplex  (Raon-SpeechChat-9B, full-duplex English conversation)
    {"audio": "<base64 audio>", "response_seconds": 8, "system_prompt": "...", "speak_first": false,
     "speaker_audio": "<base64 audio>"}
    The model hears the audio frame by frame and speaks while it listens. `response_seconds` of silence
    is appended so it can finish its turn. Returns the assistant channel:
    {"audio": "<base64 wav>", "sampling_rate": 24000, "text": "...", "first_speech_seconds": 2.1,
     "audio_seconds": 14.2, "processing_seconds": 9.8, "rtf": 0.69, "text_events": [[seconds, "text"], ...]}

tts     (Raon-OpenTTS 1B / 0.3B, zero-shot English text-to-speech)
    {"text": "...", "ref_audio": "<base64 audio>", "ref_text": "what the reference says",
     "nfe_step": 32, "speed": 1.0, "seed": 0, "response_format": "wav" | "json"}
    Returns audio/wav (16 kHz) in the voice of the reference clip, or JSON with the audio in base64 and timings.

vision  (Raon-VisionEncoder, image and text embeddings)
    {"images": ["<base64 image>", ...], "texts": ["a cat", ...], "max_num_patches": 256}
    Returns {"image_embeddings": [[1152 floats]], "text_embeddings": [[1152 floats]],
             "probs": [[per-text probability for each image]]}; "probs" only when both are sent.

Base64 values may also be data URLs ("data:audio/wav;base64,...").
"""
import ast
import base64
import glob
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import traceback
import wave

import torch
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

HANDLER = os.environ["RAON_HANDLER"]
MODEL_DIR = os.environ.get("RAON_MODEL_DIR", "/opt/ml/model")
DEVICE = "cuda"

app = FastAPI()
gpu = threading.Lock()   # one request on the GPU at a time
state = {"ready": False}
serve = None             # set by the loader: serve(body) -> Response


def b64bytes(value):
    if not isinstance(value, str) or not value:
        raise ValueError("expected a base64 string")
    if value.startswith("data:"):
        value = value.split(",", 1)[1]
    return base64.b64decode(value)


def to_temp(value, suffix):
    f = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    f.write(b64bytes(value))
    f.close()
    return f.name


def wav_bytes(samples, rate):
    """float mono samples in [-1, 1] -> 16-bit PCM WAV."""
    pcm = (torch.as_tensor(samples).float().clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy().tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


# ------------------------------------------------------------------ duplex

def load_duplex():
    from raon import RaonPipeline

    pipe = RaonPipeline(MODEL_DIR, device=DEVICE, dtype="bfloat16")
    rate = pipe.processor.sampling_rate
    fps = float(pipe.processor.frame_rate)
    line = re.compile(r"\[(\w+)\] f=(\d+) text=(.*) out_rms=([\d.]+) in_rms=([\d.]+) ntok=(\d+)")
    print(f"RAON duplex ready: {rate} Hz, {fps} frames/s", flush=True)

    def run(body):
        src = to_temp(body["audio"], ".wav")
        spk = to_temp(body["speaker_audio"], ".wav") if body.get("speaker_audio") else None
        out = tempfile.mkdtemp()
        try:
            audio = pipe.load_audio(src)
            tail = float(body.get("response_seconds", 8.0))
            if tail > 0:
                audio = torch.cat([audio, torch.zeros((1, int(tail * rate)), dtype=audio.dtype, device=audio.device)], dim=1)
            kw = {k: body[k] for k in ("system_prompt", "speak_first", "temperature", "top_p", "top_k",
                                       "sil_penalty", "bc_penalty", "eos_penalty") if body.get(k) is not None}
            t0 = time.time()
            summary = pipe.duplex(audio_input=audio, output_dir=out, speaker_audio=spk, **kw)
            dt = time.time() - t0
            events, first_speech, rms = [], None, []
            for row in open(os.path.join(out, "frame_log.txt"), encoding="utf-8"):
                m = line.match(row.strip())
                if not m:
                    continue
                t = int(m.group(2)) / fps
                level = float(m.group(4))
                rms.append(round(level, 4))
                if first_speech is None and level > 0.01:
                    first_speech = round(t, 2)
                if m.group(3) != "-":
                    try:
                        events.append([round(t, 2), ast.literal_eval(m.group(3))])
                    except (ValueError, SyntaxError):
                        events.append([round(t, 2), m.group(3)])
            seconds = summary["assistant_duration_sec"]
            with open(os.path.join(out, "assistant.wav"), "rb") as f:
                audio_out = f.read()
            return JSONResponse({
                "audio": base64.b64encode(audio_out).decode(), "sampling_rate": summary["sampling_rate"],
                "text": "".join(e[1] for e in events).strip(), "text_events": events,
                "first_speech_seconds": first_speech, "input_seconds": round(seconds - tail, 2),
                "audio_seconds": round(seconds, 2), "processing_seconds": round(dt, 2),
                "rtf": round(dt / max(seconds, 1e-6), 3), "frames_per_second": fps, "rms": rms})
        finally:
            for path in filter(None, (src, spk)):
                os.unlink(path)
            for path in glob.glob(os.path.join(out, "*")):
                os.unlink(path)
            os.rmdir(out)

    return run


# --------------------------------------------------------------------- tts

def load_tts():
    import hydra
    from ema_pytorch import EMA
    from f5_tts.infer import utils_infer as U
    from f5_tts.model import CFM
    from f5_tts.model.utils import get_tokenizer
    from omegaconf import OmegaConf
    import soundfile as sf
    import torchaudio

    def read_audio(path, *args, **kwargs):
        data, rate = sf.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), rate

    # Recent torchaudio hands file reading to TorchCodec, which is not a dependency of Raon-OpenTTS.
    # The reference clip is a WAV file, so libsndfile reads it just as well.
    torchaudio.load = read_audio

    cfg = OmegaConf.load(os.path.join(MODEL_DIR, "config.yaml")).model
    vocab_char_map, vocab_size = get_tokenizer(os.path.join(MODEL_DIR, "vocab.txt"), "custom")
    ckpt_path = sorted(glob.glob(os.path.join(MODEL_DIR, "model_*.pt")))[-1]
    print(f"RAON tts: loading {ckpt_path}", flush=True)
    try:
        # mmap: the checkpoint also carries training state; only the EMA weights are read into memory.
        ckpt = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=True)
    except Exception as e:  # checkpoints saved with extra Python objects need the full unpickler
        print(f"RAON tts: weights_only load failed ({type(e).__name__}); loading with the full unpickler", flush=True)
        ckpt = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
    weights = ckpt["ema_model_state_dict"]
    # The published vocab.txt lists a few more characters than the checkpoint has text embeddings for.
    # Size the model from the checkpoint and treat the characters beyond it as unknown (id 0), as the
    # tokenizer does for any character outside the vocabulary. Letters, digits and punctuation come first in the file.
    rows = weights["ema_model.transformer.text_embed.text_embed.weight"].shape[0] - 1
    if rows != vocab_size:
        print(f"RAON tts: vocab.txt has {vocab_size} entries, the checkpoint {rows}; using the first {rows}", flush=True)
        vocab_char_map = {ch: i for ch, i in vocab_char_map.items() if i < rows}
        vocab_size = rows
    model = CFM(
        transformer=hydra.utils.get_class(f"f5_tts.model.{cfg.backbone}")(
            **cfg.arch, text_num_embeds=vocab_size, mel_dim=cfg.mel_spec.n_mel_channels),
        mel_spec_kwargs=cfg.mel_spec, vocab_char_map=vocab_char_map).to(DEVICE)
    ema = EMA(model, include_online_model=False).to(DEVICE)
    ema.load_state_dict(weights)
    del ckpt, weights
    for key, param in ema.ema_model.state_dict().items():
        model.state_dict()[key].copy_(param)
    del ema
    model.eval()
    kind = cfg.mel_spec.mel_spec_type
    vocoder = U.load_vocoder(vocoder_name=kind, is_local=True, local_path="/opt/aux/tts-hifigan-libritts-16kHz", device=DEVICE)
    print(f"RAON tts ready: {cfg.name}, {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters, vocoder {kind}", flush=True)

    def run(body):
        for key in ("text", "ref_audio", "ref_text"):
            if not body.get(key):
                raise ValueError(f'"{key}" is required: the model speaks "text" in the voice of "ref_audio", whose words are "ref_text"')
        ref = to_temp(body["ref_audio"], ".wav")
        try:
            if body.get("seed") is not None:
                torch.manual_seed(int(body["seed"]))
            lower = body.get("lowercase", True)  # KRAFTON's own inference script lower-cases both texts
            ref_text = body["ref_text"].lower() if lower else body["ref_text"]
            text = body["text"].lower() if lower else body["text"]
            t0 = time.time()
            with torch.inference_mode():
                audio, rate, _ = U.infer_process(
                    ref, ref_text, text, model, vocoder, mel_spec_type=kind, show_info=lambda *_: None,
                    nfe_step=int(body.get("nfe_step", U.nfe_step)), cfg_strength=float(body.get("cfg_strength", U.cfg_strength)),
                    speed=float(body.get("speed", U.speed)), device=DEVICE)
            dt = time.time() - t0
            wav = wav_bytes(audio, rate)
            seconds = len(audio) / rate
            if body.get("response_format") == "json":
                return JSONResponse({"audio": base64.b64encode(wav).decode(), "sampling_rate": rate,
                                     "audio_seconds": round(seconds, 2), "processing_seconds": round(dt, 3),
                                     "rtf": round(dt / max(seconds, 1e-6), 4)})
            return Response(content=wav, media_type="audio/wav")
        finally:
            os.unlink(ref)

    return run


# ------------------------------------------------------------------ vision

def load_vision():
    from PIL import Image
    from transformers import AutoModel

    sys.path.insert(0, MODEL_DIR)  # the checkpoint ships its own raon_vision_encoder package
    model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True).to(device=DEVICE, dtype=torch.bfloat16).eval()
    processor = model.get_processor(MODEL_DIR)
    print(f"RAON vision ready: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters", flush=True)

    def on_gpu(inputs):
        return {k: (v.to(DEVICE, dtype=torch.bfloat16) if v.is_floating_point() else v.to(DEVICE)) for k, v in inputs.items()}

    def run(body):
        images, texts = body.get("images") or [], body.get("texts") or []
        if not images and not texts:
            raise ValueError('send "images" (base64), "texts", or both')
        out = {}
        t0 = time.time()
        with torch.inference_mode():
            if images:
                pil = [Image.open(io.BytesIO(b64bytes(x))) for x in images]
                kw = {"max_num_patches": int(body["max_num_patches"])} if body.get("max_num_patches") else {}
                img = model.encode_image(**on_gpu(processor(images=pil, **kw)))
                out["image_embeddings"] = img.float().cpu().tolist()
            if texts:
                txt = model.encode_text(**on_gpu(processor(text=list(texts))))
                out["text_embeddings"] = txt.float().cpu().tolist()
            if images and texts:
                logits = model.logit_scale.exp() * (img @ txt.T) + model.logit_bias
                out["probs"] = logits.float().softmax(dim=-1).cpu().tolist()
        out["processing_seconds"] = round(time.time() - t0, 3)
        return JSONResponse(out)

    return run


LOADERS = {"duplex": load_duplex, "tts": load_tts, "vision": load_vision}


def load():
    global serve
    try:
        t0 = time.time()
        serve = LOADERS[HANDLER]()
        state["ready"] = True
        print(f"RAON server: {HANDLER} loaded in {time.time() - t0:.0f}s, "
              f"GPU memory {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    except Exception:
        traceback.print_exc()
        print("RAON server: failed to start", flush=True)
        os._exit(1)


@app.get("/ping")
def ping():
    return Response(status_code=200 if state["ready"] else 503)


@app.post("/invocations")
async def invocations(request: Request):
    try:
        body = json.loads(await request.body())
        if not isinstance(body, dict):
            raise ValueError("the request body must be a JSON object")
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    if not state["ready"]:
        return JSONResponse({"error": "the model is still loading"}, status_code=503)

    def work():
        with gpu:
            return serve(body)

    try:
        return await app.state.run(work)
    except (KeyError, ValueError) as e:
        return JSONResponse({"error": f"bad request: {e}"}, status_code=400)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


if __name__ == "__main__":
    from starlette.concurrency import run_in_threadpool

    app.state.run = run_in_threadpool  # inference runs off the event loop so /ping keeps answering
    threading.Thread(target=load, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="warning")
