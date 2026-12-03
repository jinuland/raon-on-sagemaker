#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["boto3>=1.43"]
# ///
"""Deploy KRAFTON's Raon models to Amazon SageMaker real-time endpoints.

Start from an empty account and end with a working endpoint:

    uv run deploy.py --model nano   --regions us-west-2,us-east-2,ap-northeast-2 deploy
    uv run deploy.py --model mini   --regions us-east-2,us-west-2,us-east-1 deploy
    uv run deploy.py --model speech --regions us-east-2,us-east-1,us-west-2 deploy --rounds 3

Models (--model):

    nano         Raon-1 nano, text                         24 GB GPU    Apache 2.0
    mini         Raon-1 mini, text                         96 GB GPU    Apache 2.0
    speech       Raon-Speech-9B, speech in and out         48 GB GPU    CC BY-NC 4.0
    axk2         A.X-K2 Raon-Speech 21B                    96 GB GPU    CC BY-NC 4.0
    speechchat   Raon-SpeechChat-9B, full-duplex chat      48 GB GPU    CC BY-NC 4.0
    tts          Raon-OpenTTS-1B, English voice cloning    24 GB GPU    CC BY-NC 4.0
    tts-small    Raon-OpenTTS-0.3B                         24 GB GPU    CC BY-NC 4.0
    vision       Raon-VisionEncoder, image/text embeddings 24 GB GPU    Apache 2.0

Commands (each is safe to re-run; things that already exist are skipped):

    regions   where the model's GPU instances are offered, with price and your quota
    prepare   per region: S3 bucket, ECR repo, IAM roles, CodeBuild project, weights -> S3,
              serving image -> ECR, model package, SageMaker model, endpoint config
    deploy    try the regions in order until one has GPU capacity; prepares a region first if needed
    status    what exists in each region
    test      one request per capability of the running endpoint
    logs      start-up milestones and the tail of the container log
    down      delete the endpoint (stops billing)
    destroy   delete everything this script created in the regions (--roles: the IAM roles too)

--regions is a comma-separated list tried in the order given. Use --profile for a named AWS profile.
--instance-types replaces the model's own instance list, for example to stay within a quota.
"""
import argparse
import base64
import io
import json
import re
import struct
import sys
import time
import wave
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "containers"
SAMPLES = ROOT / "examples" / "samples"

BUILD_PROJECT = "raon-build"
EXEC_ROLE = "raon-sagemaker-execution-role"
BUILD_ROLE = "raon-codebuild-role"
SRC_KEY = "raon/build/src.zip"
# NVIDIA driver 580. The Raon-1 vLLM fork is built for CUDA 13 and needs it; the other images run on it too.
INFERENCE_AMI = "al2023-ami-sagemaker-inference-gpu-4-1"
TAGS = [{"Key": "project", "Value": "raon"}]
DEFAULT_PROMPT = "환불 규정을 묻는 고객에게 보낼 답장을 세 문장으로 써줘. 환불은 구매 후 7일 이내만 가능해."


@dataclass
class Image:
    key: str            # folder under containers/
    repo: str           # ECR repository
    build_args: dict    # docker build arguments
    track: str = ""     # "<git url> <branch>": tag the image with that branch's commit at build time


IMAGES = {
    # KRAFTON's vLLM fork: Raon-1 nano and mini.
    "vllm": Image("vllm", "raon-vllm", {"VLLM_REF": "raon"}, track="https://github.com/krafton-ai/vllm.git raon"),
    # KRAFTON's vLLM-Omni on the vLLM 0.20.0 release image: the speech language models.
    "omni": Image("omni", "raon-omni", {"OMNI_REF": "feat/axk2_raon_speech",
                                        "OMNI_COMMIT": "7bcaf21df881bda4280cbbf9752fc356e753d3bb"}),
    # PyTorch with KRAFTON's own inference code: full-duplex speech chat, OpenTTS, the vision encoder.
    "torch": Image("torch", "raon-torch", {"RAON_SPEECH_COMMIT": "afec41185e27653aa905d4ad28a7b8497681275e",
                                           "OPENTTS_COMMIT": "0dd28405c9348e9505c2a1c92a250cb3beffd950"}),
}

G24 = ["ml.g6.2xlarge", "ml.g5.2xlarge", "ml.g6.4xlarge", "ml.g5.4xlarge", "ml.g6e.xlarge"]   # 24 GB first, 48 GB last
G48 = ["ml.g6e.xlarge", "ml.g6e.2xlarge", "ml.g6e.4xlarge"]                                   # L40S 48 GB
G96 = ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g7e.8xlarge"]                                  # RTX PRO 6000 Blackwell


@dataclass
class Model:
    key: str
    name: str            # endpoint, endpoint config, SageMaker model, model package group
    image: str           # key of IMAGES
    kind: str            # request format: chat | speech | duplex | tts | vision
    sources: list        # [(hf repo, revision, sub-folder)]; the first is the model itself
    pools: list          # instance types in priority order; SageMaker falls back down the list
    env: dict            # read by the container's serve script
    license: str
    startup_timeout: int = 900      # seconds the container gets to answer /ping
    download_timeout: int = 900     # seconds to copy the weights from S3 onto the instance
    weights_key: str = ""           # models that share one copy of the weights name the same key

    @property
    def hf_repo(self):
        return self.sources[0][0]

    @property
    def hf_revision(self):
        return self.sources[0][1]

    @property
    def served_name(self):
        return self.env.get("RAON_SERVED_NAME", self.name)

    @property
    def weights_prefix(self):
        revs = "-".join(rev[:8] for _, rev, _ in self.sources)
        return f"raon/{self.weights_key or self.key}/weights/{revs}/"


MINI = ("KRAFTON/Raon-1-mini", "0e4f53b9a81dd0fac2da1cf0967a8a960b9f7e25", ".")
MINI_DRAFT = ("KRAFTON/Raon-1-mini-dflash2", "c4e70b4b6c4aeeabeb00049c8fbe361d607d681b", "dflash2")
MINI_ARGS = "--max-num-batched-tokens 16384 --max-num-seqs 128 --kv-cache-dtype fp8_e4m3 --enable-prefix-caching"

MODELS = {m.key: m for m in [
    # ---- text (Apache 2.0) ----
    # 3.1B parameters (1.5B effective), bfloat16, about 6 GiB on the GPU.
    # Needs an Ampere-or-newer GPU with 24 GB. T4 (g4dn) does not work: the model's kernels fail at start-up.
    Model(key="nano", name="raon-1-nano", image="vllm", kind="chat", license="Apache-2.0",
          sources=[("KRAFTON/Raon-1-nano", "0c735595d7a524618fe6ae029f8b956089690748", ".")],
          pools=G24, env={"RAON_SERVED_NAME": "Raon-1-nano", "RAON_MAX_MODEL_LEN": "65536"},
          startup_timeout=600, download_timeout=600),
    # 28.8B parameters (4.3B active per token), MXFP8, about 31 GiB on the GPU.
    # Needs a Hopper-or-newer GPU. Verified on g7e (RTX PRO 6000 Blackwell, 96 GB).
    # L40S (g6e) does not work: the weights load, then the engine stops with CUDA_ERROR_INVALID_CLUSTER_SIZE.
    # The DFlash2 draft model is copied next to the weights (dflash2/) but speculative decoding is not switched on:
    # with "--spec-method dflash --spec-model /opt/ml/model/dflash2 --spec-tokens 7" the engine ran out of GPU memory
    # while allocating the KV cache on this 96 GB GPU, in all four settings tried (--gpu-memory-utilization 0.85 and
    # 0.70, --kv-cache-memory 16 GiB and 4 GiB). To experiment, add those flags to RAON_EXTRA_ARGS below.
    Model(key="mini", name="raon-1-mini", image="vllm", kind="chat", license="Apache-2.0",
          sources=[MINI, MINI_DRAFT], pools=G96,
          env={"RAON_SERVED_NAME": "Raon-1-mini", "RAON_MAX_MODEL_LEN": "262144", "RAON_DTYPE": "auto",
               "RAON_EXTRA_ARGS": MINI_ARGS},
          startup_timeout=1200, download_timeout=1800),

    # ---- speech (CC BY-NC 4.0: research and non-commercial use) ----
    # 9B speech language model, Korean and English: speech-to-text, text-to-speech, voice cloning, spoken QA.
    # Served with vLLM-Omni's default two-stage config: audio is returned once the whole sentence is generated.
    # The async-chunk config (raon_async_chunk.yaml) started but never returned audio on this build, so it is not offered.
    Model(key="speech", name="raon-speech-9b", image="omni", kind="speech", license="CC-BY-NC-4.0",
          sources=[("KRAFTON/Raon-Speech-9B", "cd84c5bf53f6a7f8747f653dbbe7fc5e3c3471a4", ".")],
          pools=G48, env={"RAON_SERVED_NAME": "Raon-Speech-9B",
                          "RAON_STAGE_CONFIG": "vllm_omni/model_executor/stage_configs/raon.yaml"},
          startup_timeout=1500, download_timeout=1200),
    # 21.2B (3.5B active) speech language model on SK Telecom's A.X K2 Light backbone. 42 GB of weights, 96 GB GPU.
    Model(key="axk2", name="ax-k2-raon-speech-21b", image="omni", kind="speech", license="CC-BY-NC-4.0",
          sources=[("KRAFTON/A.X-K2-Raon-Speech-21B-A3B", "bf9c08d4fd96067b58bf4db07016dfc74fe2db4f", ".")],
          pools=G96, env={"RAON_SERVED_NAME": "A.X-K2-Raon-Speech-21B-A3B", "VLLM_MLA_DISABLE": "1",
                          "RAON_STAGE_CONFIG": "examples/offline_inference/raon/raon_axk1_local.yaml"},
          startup_timeout=2400, download_timeout=2400),
    # Full-duplex English conversation: listens and speaks at the same time. Served turn by turn:
    # one request carries the user's audio, the answer carries what the model said while listening.
    Model(key="speechchat", name="raon-speechchat-9b", image="torch", kind="duplex", license="CC-BY-NC-4.0",
          sources=[("KRAFTON/Raon-SpeechChat-9B", "a8bac78f596839edde5fb977fa435abf52a07a2b", ".")],
          pools=G48, env={"RAON_HANDLER": "duplex"}, startup_timeout=1500, download_timeout=1200),
    # Zero-shot English text-to-speech (voice cloning from a reference clip), 1B and 0.3B.
    Model(key="tts", name="raon-opentts-1b", image="torch", kind="tts", license="CC-BY-NC-4.0",
          sources=[("KRAFTON/Raon-OpenTTS-1B", "42dcf596fca22ecdec0a7555a3e2179ef7548971", ".")],
          pools=G24, env={"RAON_HANDLER": "tts"}),
    Model(key="tts-small", name="raon-opentts-0-3b", image="torch", kind="tts", license="CC-BY-NC-4.0",
          sources=[("KRAFTON/Raon-OpenTTS-0.3B", "37ed4d706720d8a5f0c6427de34e8ddac8d0ba9e", ".")],
          pools=G24, env={"RAON_HANDLER": "tts"}),

    # ---- vision (Apache 2.0) ----
    # 1.14B image-text encoder: embeddings for zero-shot classification and retrieval.
    Model(key="vision", name="raon-vision-encoder", image="torch", kind="vision", license="Apache-2.0",
          sources=[("KRAFTON/Raon-VisionEncoder", "369acbac523d034a17f9e5d5e162493718566ad6", ".")],
          pools=G24, env={"RAON_HANDLER": "vision"}),
]}


class Ctx:
    """One AWS region."""

    def __init__(self, session, region, account):
        self.session, self.region, self.account = session, region, account
        self.bucket = f"sagemaker-{region}-{account}"
        self.exec_role_arn = f"arn:aws:iam::{account}:role/{EXEC_ROLE}"
        self.build_role_arn = f"arn:aws:iam::{account}:role/{BUILD_ROLE}"

    def client(self, name, region=None):
        # Bounded timeouts so a stalled connection fails and is retried instead of hanging.
        # The price list API throttles hard when many regions are read at once: back off instead of failing.
        retries = {"max_attempts": 12, "mode": "adaptive"} if name == "pricing" else {"max_attempts": 5, "mode": "standard"}
        cfg = Config(connect_timeout=10, read_timeout=90, retries=retries)
        return self.session.client(name, region_name=region or self.region, config=cfg)

    def weights_uri(self, m):
        return f"s3://{self.bucket}/{m.weights_prefix}"

    def log(self, msg):
        print(f"[{self.region}] {msg}", flush=True)


class Stop(Exception):
    """A step failed in a way the caller should report, not a crash."""


def missing(err):
    """True when a ClientError means 'that resource is not there'."""
    code = err.response["Error"]["Code"]
    msg = err.response["Error"].get("Message", "")
    return (code in ("404", "NoSuchBucket", "NotFound", "NoSuchEntity", "ResourceNotFoundException",
                     "RepositoryNotFoundException", "ImageNotFoundException", "ResourceNotFound")
            or "Could not find" in msg or "does not exist" in msg or "not found" in msg.lower())


def describe_endpoint(c, m):
    try:
        return c.client("sagemaker").describe_endpoint(EndpointName=m.name)
    except ClientError as e:
        if missing(e):
            return None
        raise


# ------------------------------------------------------------------ regions

def offered(c, m):
    """{instance type: USD per hour} for the model's instance types that SageMaker hosting sells in this region."""
    pricing = c.client("pricing", region="us-east-1")
    out = {}
    for t in m.pools:
        r = pricing.get_products(ServiceCode="AmazonSageMaker", Filters=[
            {"Type": "TERM_MATCH", "Field": "instanceName", "Value": t},
            {"Type": "TERM_MATCH", "Field": "regionCode", "Value": c.region},
            {"Type": "TERM_MATCH", "Field": "component", "Value": "Hosting"}])
        for p in r["PriceList"]:
            for term in json.loads(p)["terms"].get("OnDemand", {}).values():
                for dim in term["priceDimensions"].values():
                    out[t] = float(dim["pricePerUnit"]["USD"])
    return out


def quotas(c, m):
    """{instance type: endpoint quota} for the model's instance types."""
    out = {}
    try:
        for page in c.client("service-quotas").get_paginator("list_service_quotas").paginate(ServiceCode="sagemaker"):
            for q in page["Quotas"]:
                name = q["QuotaName"]
                if name.endswith(" for endpoint usage") and name.split(" ")[0] in m.pools:
                    out[name.split(" ")[0]] = int(q["Value"])
    except (ClientError, BotoCoreError) as e:
        return {"error": f"{type(e).__name__}"}
    return out


def usable_pool(c, m):
    """The model's instance types that are both sold here and within quota, in priority order."""
    sold, quota = offered(c, m), quotas(c, m)
    if "error" in quota:  # cannot read quotas: trust the price list
        return [t for t in m.pools if t in sold]
    return [t for t in m.pools if t in sold and quota.get(t, 0) > 0]


def show_regions(session, account, m, regions):
    if not regions:
        regions = sorted(session.get_available_regions("sagemaker"))
    print(f"{m.name}: instance types in priority order: {', '.join(m.pools)}")
    print("region            instance type     USD/hour  your quota")

    def row(region):
        c = Ctx(session, region, account)
        try:
            return region, offered(c, m), quotas(c, m)
        except ClientError as e:
            return region, None, e.response["Error"]["Code"]
        except BotoCoreError as e:
            return region, None, type(e).__name__

    with ThreadPoolExecutor(4) as pool:
        for region, sold, quota in pool.map(row, regions):
            if sold is None:  # say so: a silent gap would read as "not offered here"
                print(f"{region:17s} could not be read ({quota})")
                continue
            for t in m.pools:
                if t in sold:
                    q = "?" if "error" in quota else quota.get(t, 0)
                    print(f"{region:17s} {t:17s} {sold[t]:8.3f}  {q}")
    print("\nA region is usable when it lists at least one instance type with a quota above 0. "
          "Quota is not capacity: an instance type can be within quota and still unavailable at the moment.")


# ------------------------------------------------------------------ prepare

def exec_role_policy(account):
    a = account
    return {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["s3:GetObject"], "Resource": f"arn:aws:s3:::sagemaker-*-{a}/raon/*"},
        {"Effect": "Allow", "Action": ["s3:ListBucket"], "Resource": f"arn:aws:s3:::sagemaker-*-{a}",
         "Condition": {"StringLike": {"s3:prefix": ["raon/*"]}}},
        {"Effect": "Allow", "Action": ["ecr:GetAuthorizationToken"], "Resource": "*"},
        {"Effect": "Allow", "Action": ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"],
         "Resource": f"arn:aws:ecr:*:{a}:repository/raon-*"},
        {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
         "Resource": f"arn:aws:logs:*:{a}:log-group:/aws/sagemaker/Endpoints/*"},
        {"Effect": "Allow", "Action": ["cloudwatch:PutMetricData"], "Resource": "*"},
    ]}


def build_role_policy(account):
    a = account
    return {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
         "Resource": f"arn:aws:logs:*:{a}:log-group:/aws/codebuild/raon-*"},
        {"Effect": "Allow", "Action": ["ecr:GetAuthorizationToken"], "Resource": "*"},
        {"Effect": "Allow", "Action": ["ecr:BatchCheckLayerAvailability", "ecr:InitiateLayerUpload", "ecr:UploadLayerPart",
                                       "ecr:CompleteLayerUpload", "ecr:PutImage", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"],
         "Resource": f"arn:aws:ecr:*:{a}:repository/raon-*"},
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:GetObjectVersion", "s3:PutObject", "s3:DeleteObject"],
         "Resource": f"arn:aws:s3:::sagemaker-*-{a}/raon/*"},
        {"Effect": "Allow", "Action": ["s3:ListBucket", "s3:GetBucketLocation"], "Resource": f"arn:aws:s3:::sagemaker-*-{a}"},
    ]}


def ensure_role(c, name, service, policy_name, policy):
    iam = c.client("iam")
    created = False
    try:
        iam.get_role(RoleName=name)
    except ClientError as e:
        if not missing(e):
            raise
        trust = {"Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Principal": {"Service": service}, "Action": "sts:AssumeRole"}]}
        try:
            iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust), Tags=TAGS)
            created = True
        except ClientError as e2:  # another region's prepare created it a moment ago
            if e2.response["Error"]["Code"] != "EntityAlreadyExists":
                raise
    try:
        current = iam.get_role_policy(RoleName=name, PolicyName=policy_name)["PolicyDocument"]
    except ClientError as e:
        if not missing(e):
            raise
        current = None
    changed = current != policy
    if changed:
        iam.put_role_policy(RoleName=name, PolicyName=policy_name, PolicyDocument=json.dumps(policy))
    c.log(f"role {name}: {'created' if created else 'exists'}, policy {'applied' if changed else 'unchanged'}")
    return created or changed


def bootstrap(c, m):
    s3 = c.client("s3")
    try:
        s3.head_bucket(Bucket=c.bucket)
        c.log(f"bucket {c.bucket}: exists")
    except ClientError as e:
        if not missing(e):
            raise
        kw = {"Bucket": c.bucket}
        if c.region != "us-east-1":
            kw["CreateBucketConfiguration"] = {"LocationConstraint": c.region}
        s3.create_bucket(**kw)
        s3.put_public_access_block(Bucket=c.bucket, PublicAccessBlockConfiguration={
            "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
        s3.put_bucket_tagging(Bucket=c.bucket, Tagging={"TagSet": TAGS + [{"Key": "created-by", "Value": "raon-deploy"}]})
        c.log(f"bucket {c.bucket}: created (public access blocked)")

    repo = IMAGES[m.image].repo
    try:
        c.client("ecr").create_repository(repositoryName=repo, imageScanningConfiguration={"scanOnPush": True}, tags=TAGS)
        c.log(f"ecr repo {repo}: created")
    except ClientError as e:
        if e.response["Error"]["Code"] != "RepositoryAlreadyExistsException":
            raise
        c.log(f"ecr repo {repo}: exists")

    new1 = ensure_role(c, EXEC_ROLE, "sagemaker.amazonaws.com", "raon-endpoint", exec_role_policy(c.account))
    new2 = ensure_role(c, BUILD_ROLE, "codebuild.amazonaws.com", "raon-codebuild-inline", build_role_policy(c.account))
    if new1 or new2:
        c.log("waiting 20s for the IAM changes to propagate")
        time.sleep(20)

    cb = c.client("codebuild")
    params = {
        "name": BUILD_PROJECT,
        "description": "Copy Raon weights to S3 and build the SageMaker serving images",
        "source": {"type": "S3", "location": f"{c.bucket}/{SRC_KEY}"},
        "artifacts": {"type": "NO_ARTIFACTS"},
        "environment": {"type": "LINUX_CONTAINER", "image": "aws/codebuild/standard:8.0",
                        "computeType": "BUILD_GENERAL1_LARGE", "privilegedMode": True,
                        "imagePullCredentialsType": "CODEBUILD"},
        "serviceRole": c.build_role_arn,
        "timeoutInMinutes": 120,
        "logsConfig": {"cloudWatchLogs": {"status": "ENABLED", "groupName": f"/aws/codebuild/{BUILD_PROJECT}"}},
    }
    for attempt in range(8):
        try:
            cb.create_project(tags=[{"key": "project", "value": "raon"}], **params)
            c.log(f"codebuild project {BUILD_PROJECT}: created")
            break
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code == "ResourceAlreadyExistsException":
                cb.update_project(**params)
                c.log(f"codebuild project {BUILD_PROJECT}: exists")
                break
            if code == "InvalidInputException" and "AssumeRole" in e.response["Error"]["Message"] and attempt < 7:
                time.sleep(10)  # the new role is not visible to CodeBuild yet
                continue
            raise


def have_weights(c, m):
    try:
        return c.client("s3").list_objects_v2(Bucket=c.bucket, Prefix=m.weights_prefix + "_READY").get("KeyCount", 0) > 0
    except ClientError as e:
        if missing(e):
            return False
        raise


def latest_image(c, m):
    try:
        return c.client("ecr").describe_images(repositoryName=IMAGES[m.image].repo, imageIds=[{"imageTag": "latest"}])["imageDetails"][0]
    except ClientError as e:
        if missing(e):
            return None
        raise


def build(c, m, weights, image):
    img_def = IMAGES[m.image]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(SRC_DIR.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, f.relative_to(SRC_DIR).as_posix())
    c.client("s3").put_object(Bucket=c.bucket, Key=SRC_KEY, Body=buf.getvalue())
    cb = c.client("codebuild")
    env = {"HF_SOURCES": " ".join(f"{repo}@{rev}:{sub}" for repo, rev, sub in m.sources),
           "S3_WEIGHTS": c.weights_uri(m).rstrip("/"),
           "IMAGE_DIR": img_def.key, "ECR_REPO": img_def.repo, "TRACK": img_def.track,
           "BUILD_ARGS": " ".join(f"{k}={v}" for k, v in img_def.build_args.items()),
           "DO_WEIGHTS": "1" if weights else "0", "DO_IMAGE": "1" if image else "0"}
    overrides = [{"name": k, "value": v, "type": "PLAINTEXT"} for k, v in env.items()]
    what = " + ".join(x for x, on in ((f"{m.key} weights", weights), (f"{img_def.repo} image", image)) if on)
    t0 = time.time()
    for attempt in range(1, 4):
        bid = cb.start_build(projectName=BUILD_PROJECT, environmentVariablesOverride=overrides)["build"]["id"]
        c.log(f"build started: {what} (10-40 minutes)")
        last = None
        while True:
            b = cb.batch_get_builds(ids=[bid])["builds"][0]
            if b.get("currentPhase") != last:
                last = b.get("currentPhase")
                c.log(f"  build [{int(time.time() - t0):4d}s] {b['buildStatus']} / {last}")
            if b["buildStatus"] != "IN_PROGRESS":
                break
            time.sleep(20)
        if b["buildStatus"] == "SUCCEEDED":
            # Trust the registry, not the build status: the image must have been pushed by this build.
            img = latest_image(c, m)
            if image and (img is None or img["imagePushedAt"].timestamp() < t0 - 60):
                raise Stop("the build reported success but no new image reached ECR; see the CodeBuild log")
            c.log(f"build succeeded in {int(time.time() - t0)}s")
            return
        contexts = [(x.get("statusCode"), x.get("message") or "") for p in b.get("phases", []) for x in p.get("contexts", [])
                    if x.get("statusCode") or x.get("message")]
        # A freshly changed role policy can take a few seconds to reach CodeBuild.
        if attempt < 3 and any(code == "ACCESS_DENIED" for code, _ in contexts):
            c.log("  build was denied access right after an IAM change; retrying in 30s")
            time.sleep(30)
            continue
        for code, msg in contexts:
            c.log(f"    {code}: {msg[:400]}")
        lg = b.get("logs", {})
        if lg.get("groupName") and lg.get("streamName"):
            try:
                ev = c.client("logs").get_log_events(logGroupName=lg["groupName"], logStreamName=lg["streamName"],
                                                     limit=40, startFromHead=False)
                for e in ev["events"]:
                    c.log("    " + e["message"].rstrip()[:300])
            except ClientError:
                pass
        raise Stop(f"build {b['buildStatus']}")


def registered(c, m):
    """True when the model and endpoint config exist and the config uses the instance types asked for now."""
    sm = c.client("sagemaker")
    try:
        model = sm.describe_model(ModelName=m.name)
        variant = sm.describe_endpoint_config(EndpointConfigName=m.name)["ProductionVariants"][0]
        have = [p["InstanceType"] for p in variant.get("InstancePools", [])] or [variant.get("InstanceType")]
        if have != usable_pool(c, m):
            return False
        # A rebuilt image or changed settings must reach the endpoint: compare with what the model package pins.
        pkg = sm.describe_model_package(ModelPackageName=model["Containers"][0]["ModelPackageName"])
        spec = pkg["InferenceSpecification"]["Containers"][0]
        img = latest_image(c, m)
        return img is not None and spec["Image"].endswith(img["imageDigest"]) and spec.get("Environment", {}) == m.env
    except ClientError as e:
        if missing(e) or e.response["Error"]["Code"] == "ValidationException":
            return False
        raise


def register(c, m):
    sm = c.client("sagemaker")
    pool = usable_pool(c, m)
    if not pool:
        raise Stop(f"none of {', '.join(m.pools)} is both offered and within quota here; run `regions` to pick a region")
    img = latest_image(c, m)
    image = f"{c.account}.dkr.ecr.{c.region}.amazonaws.com/{IMAGES[m.image].repo}@{img['imageDigest']}"
    image_tag = next((t for t in img.get("imageTags", []) if t != "latest"), "unknown")
    try:
        sm.describe_model_package_group(ModelPackageGroupName=m.name)
    except ClientError as e:
        if not missing(e):
            raise
        sm.create_model_package_group(
            ModelPackageGroupName=m.name, Tags=TAGS,
            ModelPackageGroupDescription=f"{m.hf_repo} on the {IMAGES[m.image].repo} serving image (network-isolated)")
    pkg = sm.create_model_package(
        ModelPackageGroupName=m.name,
        ModelPackageDescription=(f"{m.hf_repo} (HF rev {m.hf_revision[:8]}, {m.license}) on image "
                                 f"{IMAGES[m.image].repo}:{image_tag}. Needs InferenceAmiVersion {INFERENCE_AMI}."),
        InferenceSpecification={
            "Containers": [{
                "Image": image,
                "ModelDataSource": {"S3DataSource": {"S3Uri": c.weights_uri(m), "S3DataType": "S3Prefix", "CompressionType": "None"}},
                "Environment": m.env,
            }],
            "SupportedContentTypes": ["application/json"],
            "SupportedResponseMIMETypes": ["application/json", "text/event-stream", "audio/wav"],
            "SupportedRealtimeInferenceInstanceTypes": pool,
        },
        ModelApprovalStatus="Approved",
        CustomerMetadataProperties={"hf_repo": m.hf_repo, "hf_revision": m.hf_revision, "image_tag": image_tag,
                                    "license": m.license, "inference_ami": INFERENCE_AMI},
    )["ModelPackageArn"]
    for delete, kw in ((sm.delete_endpoint_config, {"EndpointConfigName": m.name}), (sm.delete_model, {"ModelName": m.name})):
        try:
            delete(**kw)
        except ClientError as e:
            if not (missing(e) or e.response["Error"]["Code"] == "ValidationException"):
                raise
    sm.create_model(ModelName=m.name, ExecutionRoleArn=c.exec_role_arn, Containers=[{"ModelPackageName": pkg}],
                    EnableNetworkIsolation=True, Tags=TAGS)
    variant = {"VariantName": "AllTraffic", "ModelName": m.name, "InitialInstanceCount": 1,
               "InferenceAmiVersion": INFERENCE_AMI,
               "ModelDataDownloadTimeoutInSeconds": m.download_timeout,
               "ContainerStartupHealthCheckTimeoutInSeconds": m.startup_timeout}
    if len(pool) > 1:  # SageMaker rejects an instance pool with a single entry
        variant["InstancePools"] = [{"InstanceType": t, "Priority": i + 1} for i, t in enumerate(pool)]
        variant["VariantInstanceProvisionTimeoutInSeconds"] = 900
    else:
        variant["InstanceType"] = pool[0]
    sm.create_endpoint_config(EndpointConfigName=m.name, Tags=TAGS, ProductionVariants=[variant])
    c.log(f"registered model package, model and endpoint config `{m.name}` on {', '.join(pool)} (network isolation on)")


def prepare(c, m, rebuild=False):
    """Everything short of the endpoint. Skips what is already there."""
    if describe_endpoint(c, m) is not None and not rebuild:
        c.log("endpoint already exists; nothing to prepare")
        return
    bootstrap(c, m)
    need_weights = not have_weights(c, m)
    need_image = rebuild or latest_image(c, m) is None
    if need_weights or need_image:
        build(c, m, need_weights, need_image)
    else:
        c.log("weights and serving image already in place")
    if rebuild or need_image or need_weights or not registered(c, m):
        register(c, m)
    else:
        c.log("model and endpoint config already registered")


# ------------------------------------------------------- up / test / down

def container_log(c, m):
    logs = c.client("logs")
    group = f"/aws/sagemaker/Endpoints/{m.name}"
    try:
        s = logs.describe_log_streams(logGroupName=group, orderBy="LastEventTime", descending=True, limit=1)["logStreams"]
    except ClientError as e:
        if missing(e):
            return []
        raise
    if not s:
        return []
    msgs, token = [], None
    for _ in range(10):
        kw = {"logGroupName": group, "logStreamName": s[0]["logStreamName"], "startFromHead": True, "limit": 2000}
        if token:
            kw["nextToken"] = token
        r = logs.get_log_events(**kw)
        # Drop carriage returns and terminal colour codes (CloudWatch shows the escape byte as "#033").
        msgs += [re.sub(r"(#033|\x1b)\[[0-9;]*m", "", e["message"].rstrip().replace("#015", "")) for e in r["events"]]
        if not r["events"] or r["nextForwardToken"] == token:
            break
        token = r["nextForwardToken"]
    return msgs


LOG_KEYS = ("RAON ", "MiB", "Resolved architecture", "Model loading took", "init engine", "GPU KV cache",
            "Application startup complete", "Traceback", "Error", "failed to start", "Killed", "CUDA out of memory")


def show_logs(c, m):
    msgs = container_log(c, m)
    if not msgs:
        c.log("no container log yet (the instance has not started the container)")
        return
    for line in [x for x in msgs if any(k in x for k in LOG_KEYS)][:50]:
        c.log("  " + line[:260])
    c.log("  ...")
    for line in msgs[-10:]:
        c.log("  " + line[:260])


def running_on(c, m, ep):
    variant = (ep.get("ProductionVariants") or [{}])[0]
    pools = variant.get("InstancePools") or []
    if pools:
        return ", ".join(p["InstanceType"] for p in pools if p.get("CurrentInstanceCount"))
    if not variant.get("CurrentInstanceCount"):
        return ""
    try:  # single-instance-type endpoints report the type on the config, not the variant
        cfg = c.client("sagemaker").describe_endpoint_config(EndpointConfigName=ep["EndpointConfigName"])
        return cfg["ProductionVariants"][0].get("InstanceType", "")
    except ClientError:
        return ""


def up(c, m):
    """Returns 'up', or 'capacity' when no GPU could be provisioned. Raises Stop on any other failure."""
    sm = c.client("sagemaker")
    ep = describe_endpoint(c, m)
    if ep is not None and ep["EndpointStatus"] == "Failed":
        sm.delete_endpoint(EndpointName=m.name)
        while describe_endpoint(c, m) is not None:
            time.sleep(5)
        ep = None
    if ep is None:
        try:
            sm.create_endpoint(EndpointName=m.name, EndpointConfigName=m.name, Tags=TAGS)
        except ClientError as e:
            # Every instance type in an endpoint's pool counts against that type's quota, even while unused.
            if e.response["Error"]["Code"] == "ResourceLimitExceeded":
                raise Stop("quota: " + e.response["Error"]["Message"][:240]
                           + " Delete another endpoint, or pass --instance-types to leave that type out.") from e
            raise
        c.log(f"creating endpoint {m.name}")
    t0, last, net_errors = time.time(), None, 0
    limit = 1200 + m.download_timeout + m.startup_timeout
    while True:
        try:
            ep = describe_endpoint(c, m)
            net_errors = 0
        except (BotoCoreError, OSError) as e:
            # A dropped connection while waiting must not abandon an endpoint that may be about to bill.
            net_errors += 1
            if net_errors > 20:
                raise Stop(f"lost contact with AWS while waiting ({type(e).__name__}); check with `status`") from e
            time.sleep(30)
            continue
        if ep is None:  # someone else deleted it while we waited
            raise Stop("the endpoint was deleted while it was being created")
        st = ep["EndpointStatus"]
        if st != last:
            c.log(f"  [{int(time.time() - t0):4d}s] {st}")
            last = st
        if st == "InService":
            c.log(f"endpoint {m.name} is InService on {running_on(c, m, ep)}")
            return "up"
        if st == "Failed":
            reason = ep.get("FailureReason") or ""
            sm.delete_endpoint(EndpointName=m.name)
            if "InsufficientInstanceCapacity" in reason:
                c.log("no GPU capacity for any instance type in the pool")
                return "capacity"
            for line in [x for x in container_log(c, m) if any(k in x for k in LOG_KEYS)][-25:]:
                c.log("    " + line[:260])
            raise Stop(f"endpoint failed: {reason[:300]}")
        if time.time() - t0 > limit:
            raise Stop(f"still not InService after {limit // 60} minutes; check the console")
        time.sleep(30)


def invoke(c, m, body, accept="application/json"):
    rt = c.client("sagemaker-runtime")
    for attempt in range(4):
        try:
            r = rt.invoke_endpoint(EndpointName=m.name, ContentType="application/json", Accept=accept,
                                   Body=json.dumps(body, ensure_ascii=False).encode("utf-8"))
            return r["Body"].read()
        except ClientError as e:
            # The first request of each kind compiles kernels and can run past the 60-second invocation limit.
            if attempt < 3 and "timed out" in e.response["Error"].get("Message", ""):
                c.log("  the request ran past 60 seconds (first-request warm-up); trying again")
                continue
            raise


def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def wav_seconds(data):
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate()


def save(m, name, data):
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    path = out / f"{m.key}-{name}"
    path.write_bytes(data)
    return path.relative_to(ROOT)


def png(rgb, size=64):
    """A solid-colour PNG, so the vision test needs no image file."""
    row = b"\x00" + bytes(rgb) * size
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * size)) + chunk(b"IEND", b""))


def transcribe(c, m, wav_b64):
    j = json.loads(invoke(c, m, {"messages": [{"role": "user", "content": [
        {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + wav_b64}},
        {"type": "text", "text": "Transcribe the audio into text."}]}], "max_tokens": 256}))
    return (j["choices"][0]["message"].get("content") or "").strip()


def test(c, m, prompt):
    """One request per capability, so a fresh endpoint is shown to work end to end."""
    t0 = time.time()
    if m.kind == "chat":
        prompt = prompt or DEFAULT_PROMPT
        j = json.loads(invoke(c, m, {"model": m.served_name, "messages": [{"role": "user", "content": prompt}],
                                     "max_tokens": 600, "temperature": 0.1, "presence_penalty": 1.5}))
        c.log(f"Q: {prompt}")
        c.log(f"A: {(j['choices'][0]['message'].get('content') or '').strip()}")
        c.log(f"({j['usage']['completion_tokens']} tokens in {time.time() - t0:.1f}s; the first request after start-up is slower)")
    elif m.kind == "speech":
        text = prompt or "안녕하세요. 주문하신 상품은 내일 오전에 도착할 예정입니다."
        wav = invoke(c, m, {"input": text, "response_format": "wav"}, accept="audio/wav")
        dt = time.time() - t0
        c.log(f"text-to-speech: \"{text}\" -> {save(m, 'tts.wav', wav)} ({wav_seconds(wav):.1f}s of audio in {dt:.1f}s)")
        c.log(f"speech-to-text of that audio: {transcribe(c, m, base64.b64encode(wav).decode())}")
        c.log(f"speech-to-text of samples/ko.wav: {transcribe(c, m, b64(SAMPLES / 'ko.wav'))}")
        j = json.loads(invoke(c, m, {"messages": [{"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + b64(SAMPLES / "question_en.wav")}}]}],
            "max_tokens": 256}))
        c.log(f"spoken question samples/question_en.wav -> {(j['choices'][0]['message'].get('content') or '').strip()}")
    elif m.kind == "duplex":
        j = json.loads(invoke(c, m, {"audio": b64(SAMPLES / "question_en.wav"), "response_seconds": 8}))
        path = save(m, "answer.wav", base64.b64decode(j["audio"]))
        c.log(f"spoken question samples/question_en.wav ({j['input_seconds']}s) -> {path}")
        c.log(f"the model said: {j['text']}")
        c.log(f"it started speaking at {j['first_speech_seconds']}s; {j['audio_seconds']}s of conversation "
              f"processed in {j['processing_seconds']}s (real-time factor {j['rtf']})")
    elif m.kind == "tts":
        text = prompt or "Your order has shipped and should arrive tomorrow morning."
        ref_text = (SAMPLES / "en.txt").read_text(encoding="utf-8").strip()
        wav = invoke(c, m, {"text": text, "ref_audio": b64(SAMPLES / "en.wav"), "ref_text": ref_text}, accept="audio/wav")
        c.log(f"\"{text}\" in the voice of samples/en.wav -> {save(m, 'tts.wav', wav)} "
              f"({wav_seconds(wav):.1f}s of audio in {time.time() - t0:.1f}s)")
    elif m.kind == "vision":
        texts = ["a red square", "a blue square", "a photo of a cat"]
        j = json.loads(invoke(c, m, {"images": [base64.b64encode(png(x)).decode() for x in ((220, 30, 30), (30, 30, 220))],
                                     "texts": texts}))
        for name, probs in zip(("red image ", "blue image"), j["probs"]):
            c.log(f"{name}: " + ", ".join(f"{t} {p:.2f}" for t, p in zip(texts, probs)))
        c.log(f"embedding size {len(j['image_embeddings'][0])}, {time.time() - t0:.1f}s")


def down(c, m):
    ep = describe_endpoint(c, m)
    if ep is None:
        return False
    if ep["EndpointStatus"] in ("Creating", "Updating"):
        raise Stop(f"endpoint is {ep['EndpointStatus']}; SageMaker refuses to delete it until it is InService or Failed")
    c.client("sagemaker").delete_endpoint(EndpointName=m.name)
    while describe_endpoint(c, m) is not None:
        time.sleep(5)
    c.log(f"endpoint {m.name} deleted")
    return True


def deploy(ctxs, m, rounds, wait_minutes):
    """Try each region in order, round after round, until one has capacity."""
    for round_no in range(1, rounds + 1):
        for c in ctxs:
            ep = describe_endpoint(c, m)
            if ep is not None and ep["EndpointStatus"] == "InService":
                c.log(f"endpoint {m.name} is already InService on {running_on(c, m, ep)}")
                return c
            c.log(f"round {round_no}/{rounds}")
            try:
                prepare(c, m)
                if up(c, m) == "up":
                    return c
            except Stop as e:
                c.log(f"skipping this region: {e}")
        if round_no < rounds:
            print(f"no capacity in {', '.join(c.region for c in ctxs)}; waiting {wait_minutes} minutes before round {round_no + 1}", flush=True)
            time.sleep(wait_minutes * 60)
    return None


# ----------------------------------------------------------------- destroy

def destroy(c, roles):
    sm = c.client("sagemaker")

    def gone(fn, **kw):
        try:
            fn(**kw)
            return True
        except ClientError as e:
            if missing(e) or e.response["Error"]["Code"] in ("ResourceNotFoundException", "ValidationException"):
                return False
            raise

    for m in MODELS.values():
        down(c, m)
        gone(sm.delete_endpoint_config, EndpointConfigName=m.name)
        gone(sm.delete_model, ModelName=m.name)
        try:
            for p in sm.list_model_packages(ModelPackageGroupName=m.name)["ModelPackageSummaryList"]:
                sm.delete_model_package(ModelPackageName=p["ModelPackageArn"])
            sm.delete_model_package_group(ModelPackageGroupName=m.name)
        except ClientError as e:
            if not (missing(e) or e.response["Error"]["Code"] == "ValidationException"):
                raise
        gone(c.client("logs").delete_log_group, logGroupName=f"/aws/sagemaker/Endpoints/{m.name}")
    for project in (BUILD_PROJECT, "raon-vllm-build"):  # the second is the name earlier versions used
        gone(c.client("codebuild").delete_project, name=project)
        gone(c.client("logs").delete_log_group, logGroupName=f"/aws/codebuild/{project}")
    for img_def in IMAGES.values():
        gone(c.client("ecr").delete_repository, repositoryName=img_def.repo, force=True)
    s3, n = c.client("s3"), 0
    try:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=c.bucket, Prefix="raon/"):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                s3.delete_objects(Bucket=c.bucket, Delete={"Objects": keys})
                n += len(keys)
        ours = any(t["Key"] == "created-by" and t["Value"] == "raon-deploy"
                   for t in s3.get_bucket_tagging(Bucket=c.bucket).get("TagSet", []))
        if ours and s3.list_objects_v2(Bucket=c.bucket, MaxKeys=1).get("KeyCount", 0) == 0:
            s3.delete_bucket(Bucket=c.bucket)
    except ClientError as e:
        if not missing(e) and e.response["Error"]["Code"] != "NoSuchTagSet":
            raise
    c.log(f"deleted the endpoints, models, model packages, images, build project and {n} S3 objects under raon/")
    if roles:
        iam = c.client("iam")
        for role, pol in ((EXEC_ROLE, "raon-endpoint"), (BUILD_ROLE, "raon-codebuild-inline")):
            gone(iam.delete_role_policy, RoleName=role, PolicyName=pol)
            gone(iam.delete_role, RoleName=role)
        c.log("deleted the two IAM roles")


def status(c, m):
    lines = []
    try:
        objs = c.client("s3").list_objects_v2(Bucket=c.bucket, Prefix=m.weights_prefix).get("Contents", [])
        lines.append(f"weights {sum(o['Size'] for o in objs) / 1e9:.1f} GB" if objs else "weights -")
    except ClientError:
        lines.append("weights -")
    img = latest_image(c, m)
    lines.append(f"image {img['imageSizeInBytes'] / 1e9:.1f} GB" if img else "image -")
    lines.append("registered" if registered(c, m) else "not registered")
    ep = describe_endpoint(c, m)
    if ep is None:
        lines.append("endpoint - (not billing)")
    else:
        on = running_on(c, m, ep)
        lines.append(f"endpoint {ep['EndpointStatus']}" + (f" on {on} (billing)" if on else ""))
    c.log(f"{m.name}: " + ", ".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", help="AWS profile name")
    ap.add_argument("--regions", default="", help="comma-separated, tried in this order (default: the profile's region)")
    ap.add_argument("--model", choices=sorted(MODELS), default="nano")
    ap.add_argument("--instance-types", default="", help="comma-separated, in priority order; replaces the model's own list")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("regions", "status", "logs", "down"):
        sub.add_parser(name)
    sub.add_parser("prepare").add_argument("--rebuild", action="store_true", help="rebuild the serving image and re-register")
    d = sub.add_parser("deploy")
    d.add_argument("--rounds", type=int, default=1, help="how many times to go through the region list")
    d.add_argument("--wait-minutes", type=int, default=20, help="pause between rounds")
    sub.add_parser("test").add_argument("--prompt", default="", help="the question (text models) or the sentence to speak (speech models)")
    sub.add_parser("destroy").add_argument("--roles", action="store_true", help="also delete the two IAM roles")
    a = ap.parse_args()

    session = boto3.Session(profile_name=a.profile)
    regions = [r.strip() for r in a.regions.split(",") if r.strip()] or ([session.region_name] if session.region_name else [])
    if not regions and a.cmd != "regions":
        sys.exit("No region. Pass --regions.")
    account = session.client("sts", region_name=(regions or ["us-east-1"])[0]).get_caller_identity()["Account"]
    m = MODELS[a.model]
    if a.instance_types:
        m.pools = [x.strip() for x in a.instance_types.split(",") if x.strip()]
    ctxs = [Ctx(session, r, account) for r in regions]

    try:
        if a.cmd == "regions":
            # Without --regions, look everywhere: the point of the command is to find a region.
            show_regions(session, account, m, regions if a.regions else [])
        elif a.cmd == "prepare":
            # Regions are independent, so prepare them side by side. Roles are global: create them once first.
            ensure_role(ctxs[0], EXEC_ROLE, "sagemaker.amazonaws.com", "raon-endpoint", exec_role_policy(account))
            ensure_role(ctxs[0], BUILD_ROLE, "codebuild.amazonaws.com", "raon-codebuild-inline", build_role_policy(account))

            def one(c):
                try:
                    prepare(c, m, a.rebuild)
                    return None
                except Stop as e:
                    return f"[{c.region}] {e}"

            with ThreadPoolExecutor(len(ctxs)) as pool:
                failed = [x for x in pool.map(one, ctxs) if x]
            if failed:
                sys.exit("\n".join(failed))
        elif a.cmd == "deploy":
            c = deploy(ctxs, m, a.rounds, a.wait_minutes)
            if c is None:
                sys.exit("No endpoint came up. Where the reason above is GPU capacity, add regions (see `regions`), "
                         "raise --rounds, or try again later; any other reason needs fixing first.")
            test(c, m, "")
            print(f"\nEndpoint `{m.name}` is running in {c.region} and is billed by the hour. Delete it with:\n"
                  f"  deploy.py --model {m.key} --regions {c.region} down")
        else:
            for c in ctxs:
                if a.cmd == "status":
                    status(c, m)
                elif a.cmd == "destroy":
                    destroy(c, a.roles and c is ctxs[-1])
                elif describe_endpoint(c, m) is None:
                    c.log(f"no endpoint {m.name} here")
                elif a.cmd == "test":
                    test(c, m, a.prompt)
                elif a.cmd == "logs":
                    show_logs(c, m)
                elif a.cmd == "down":
                    down(c, m)
    except Stop as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
