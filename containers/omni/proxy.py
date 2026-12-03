"""SageMaker front door for vLLM-Omni.

SageMaker calls GET /ping and POST /invocations on port 8080. vLLM-Omni speaks the OpenAI API,
where the route depends on the task. This process starts vLLM-Omni, and forwards each invocation:

    body has "messages"  -> /v1/chat/completions   (speech-to-text, spoken or written question answering)
    body has "input"     -> /v1/audio/speech       (text-to-speech, voice cloning with "ref_audio")

To pick a route explicitly, send the header X-Amzn-SageMaker-Custom-Attributes: route=/v1/audio/speech.
The upstream status, content type and body are passed through unchanged, streamed.
"""
import json
import os
import shlex
import signal
import subprocess
import sys
import threading

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

UPSTREAM = "http://127.0.0.1:8091"
SERVED_NAME = os.environ["RAON_SERVED_NAME"]
ROUTES = ("/v1/chat/completions", "/v1/audio/speech", "/v1/completions", "/v1/models")

cmd = ["vllm-omni", "serve", os.environ["RAON_MODEL_DIR"],
       "--stage-configs-path", os.environ["RAON_STAGE_CONFIG"],
       "--host", "127.0.0.1", "--port", "8091",
       "--served-model-name", SERVED_NAME,
       "--trust-remote-code", "--omni",
       *shlex.split(os.environ.get("RAON_EXTRA_ARGS", ""))]
print("RAON proxy: starting", " ".join(cmd), flush=True)
child = subprocess.Popen(cmd)


def _watch():
    code = child.wait()
    print(f"RAON proxy: vLLM-Omni exited with code {code}; stopping the container", flush=True)
    os._exit(1)  # SageMaker restarts or fails the container; a dead engine must not keep answering /ping


threading.Thread(target=_watch, daemon=True).start()
signal.signal(signal.SIGTERM, lambda *_: (child.terminate(), sys.exit(0)))

app = FastAPI()
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=httpx.Timeout(900.0, connect=5.0))


@app.get("/ping")
async def ping():
    try:
        r = await client.get("/health", timeout=2.0)
    except httpx.HTTPError:
        return Response(status_code=503)  # still loading
    return Response(status_code=200 if r.status_code == 200 else 503)


def pick_route(body, attributes):
    for part in attributes.split(","):
        key, _, value = part.strip().partition("=")
        if key == "route" and value in ROUTES:
            return value
    if "messages" in body:
        return "/v1/chat/completions"
    if "input" in body:
        return "/v1/audio/speech"
    return None


@app.post("/invocations")
async def invocations(request: Request):
    try:
        body = json.loads(await request.body())
        if not isinstance(body, dict):
            raise ValueError
    except ValueError:
        return JSONResponse({"error": "the request body must be a JSON object"}, status_code=400)
    route = pick_route(body, request.headers.get("x-amzn-sagemaker-custom-attributes", ""))
    if route is None:
        return JSONResponse({"error": 'send "messages" (chat, speech-to-text) or "input" (text-to-speech)'}, status_code=400)
    body.setdefault("model", SERVED_NAME)
    upstream = await client.send(client.build_request("POST", route, json=body), stream=True)
    return StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code,
                             media_type=upstream.headers.get("content-type"),
                             background=BackgroundTask(upstream.aclose))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="warning")
