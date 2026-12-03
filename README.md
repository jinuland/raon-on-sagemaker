# Raon on Amazon SageMaker

KRAFTON이 공개한 Raon 모델을 Amazon SageMaker 실시간 엔드포인트로 올리는 코드입니다.
빈 계정에서 명령 하나로 시작해 호출 가능한 엔드포인트까지 갑니다. GPU 물량이 없는 리전은 건너뛰고 다음 리전에서 이어 시도합니다.

```bash
uv run deploy.py --model nano   --regions us-west-2,us-east-2,ap-northeast-2 deploy
uv run deploy.py --model mini   --regions us-east-2,us-west-2,us-east-1 deploy
uv run deploy.py --model speech --regions ap-northeast-1,us-east-2,us-east-1 deploy --rounds 3
```

## 모델

| `--model` | Hugging Face | 하는 일 | 라이선스 | GPU | 인스턴스 (우선순위 순) |
|---|---|---|---|---|---|
| `nano` | `KRAFTON/Raon-1-nano` | 텍스트 생성, 도구 호출 (3.1B) | Apache 2.0 | 24GB, Ampere 이후 | `ml.g6.2xlarge` `ml.g5.2xlarge` `ml.g6.4xlarge` `ml.g5.4xlarge` `ml.g6e.xlarge` |
| `mini` | `KRAFTON/Raon-1-mini` | 텍스트 생성, 추론 강도 6단계 (28.8B, 토큰당 4.3B 활성) | Apache 2.0 | 96GB, Hopper 이후 | `ml.g7e.2xlarge` `ml.g7e.4xlarge` `ml.g7e.8xlarge` |
| `speech` | `KRAFTON/Raon-Speech-9B` | 한국어·영어 음성 인식, 음성 합성, 목소리 복제, 음성 질문 응답 | CC BY-NC 4.0 | 48GB | `ml.g6e.xlarge` `ml.g6e.2xlarge` `ml.g6e.4xlarge` |
| `axk2` | `KRAFTON/A.X-K2-Raon-Speech-21B-A3B` | `speech`와 같은 기능, SKT A.X K2 Light 기반 (21.2B, 3.5B 활성) | CC BY-NC 4.0 | 96GB | `mini`와 같음 |
| `speechchat` | `KRAFTON/Raon-SpeechChat-9B` | 영어 전이중 대화 (들으면서 말함) | CC BY-NC 4.0 | 48GB | `speech`와 같음 |
| `tts` | `KRAFTON/Raon-OpenTTS-1B` | 영어 제로샷 음성 합성 (참조 음성의 목소리로 읽음) | CC BY-NC 4.0 | 24GB | `nano`와 같음 |
| `tts-small` | `KRAFTON/Raon-OpenTTS-0.3B` | 위의 작은 모델 | CC BY-NC 4.0 | 24GB | `nano`와 같음 |
| `vision` | `KRAFTON/Raon-VisionEncoder` | 이미지·텍스트 임베딩 (제로샷 분류, 검색) | Apache 2.0 | 24GB | `nano`와 같음 |

**CC BY-NC 4.0 모델은 연구와 비상업 용도로만 쓸 수 있습니다.** 서비스에 쓰려면 KRAFTON과 따로 협의해야 합니다.
Hugging Face 토큰은 어느 모델에도 필요 없습니다.

검증 시점은 2026년 12월 1~3일입니다. 모델마다 실제로 띄운 리전과 인스턴스는 아래 [측정값](#측정값)에 있습니다.

## 준비물

- AWS 계정과 프로파일. IAM 역할, S3, ECR, CodeBuild, SageMaker를 만들 수 있는 권한이 필요합니다.
- Python 3.10 이상과 [`uv`](https://docs.astral.sh/uv/). `uv`가 없으면 `pip install "boto3>=1.43"` 후 `python deploy.py ...`로 실행합니다.
- 엔드포인트용 GPU 쿼터. 아래 `regions` 명령으로 확인합니다.

## 1. 어느 리전에서 될지 본다

```bash
uv run deploy.py --model speech regions
```

`--regions` 없이 실행하면 모든 리전을 훑어, 이 모델의 인스턴스가 제공되는 리전과 시간당 요금, 내 계정의 쿼터를 보여 줍니다.
쿼터가 0이면 Service Quotas에서 "ml.g7e.2xlarge for endpoint usage" 같은 항목의 증액을 요청합니다.

쿼터가 있어도 물량은 따로입니다. 쿼터는 "쓸 수 있는 권리"이고, 그 시점에 리전에 빈 GPU가 있어야 실제로 뜹니다.

## 2. 배포한다

```bash
uv run deploy.py --model mini --regions us-east-2,us-west-2,us-east-1 deploy --rounds 3
```

`--regions`에 적은 순서대로 시도합니다. 한 리전에서 하는 일은 이렇습니다.

1. S3 버킷, ECR 저장소, IAM 역할 2개, CodeBuild 프로젝트를 만든다.
2. CodeBuild가 가중치를 Hugging Face에서 S3로 복사하고 서빙 이미지를 빌드한다. 5~25분.
3. 모델 패키지, SageMaker 모델, 엔드포인트 구성을 등록한다.
4. 엔드포인트를 만든다. GPU가 잡히면 `InService`가 되고, 모델에 맞는 시험 요청을 보내 결과를 출력한다.
5. GPU 물량이 없으면(`InsufficientInstanceCapacity`) 16분쯤 뒤 실패한다. 실패한 엔드포인트를 지우고 다음 리전으로 넘어간다.

`--rounds 3`은 리전 목록을 세 바퀴까지 돈다는 뜻이고, 바퀴 사이에 20분을 쉽니다(`--wait-minutes`).
이미 준비된 리전은 1~3단계를 건너뛰므로 두 번째 바퀴부터는 엔드포인트 생성만 다시 시도합니다.

**엔드포인트는 떠 있는 동안 시간당 과금됩니다.** 다 쓰면 내립니다.

```bash
uv run deploy.py --model mini --regions us-east-2 down
```

### 리전을 미리 준비해 두기

준비(1~3단계)는 과금이 거의 없고 리전끼리 독립이라, 후보 리전을 한꺼번에 준비해 둘 수 있습니다.
그러면 `deploy`가 리전마다 16분씩만 쓰고 넘어갑니다.

```bash
uv run deploy.py --model mini --regions us-east-2,us-west-2,us-east-1,ap-northeast-2 prepare
```

### 물량에 대해 겪은 것

- **같은 인스턴스라도 리전에 따라 사정이 전혀 다릅니다.** mini(`ml.g7e`)는 us-west-2와 us-east-1에서 이틀 동안 스무 번 넘게 실패했고, us-east-2에서는 처음 시도에 잡혔습니다.
- **시간대도 큽니다.** 12월 3일 새벽(한국 시간, 미국은 업무 시간)에는 미국 세 리전에서 24GB급(`ml.g6`·`ml.g5`)조차 잡히지 않았고, 같은 시각 서울에서는 바로 잡혔습니다. 48GB(`ml.g6e`)는 도쿄에서, 96GB(`ml.g7e`)는 us-east-2와 서울에서 잡혔습니다.
- 한 번 실패한 리전도 20~30분 뒤 다시 시도하면 잡히는 경우가 있었습니다. `--rounds`를 2 이상으로 줍니다.
- 실패한 시도에는 인스턴스 요금이 붙지 않습니다. 오래 걸릴 뿐입니다.
- 서비스로 운영하려면 재시도에 기대지 말고 용량을 미리 확보하는 방법을 AWS 담당자와 상의하세요.

### 쿼터와 인스턴스 유형

엔드포인트는 인스턴스 유형 여러 개를 우선순위로 걸어 둡니다(인스턴스 풀). 이때 **풀에 든 유형 하나하나가 그 유형의 쿼터를 1씩 차지합니다.** 실제로 쓰지 않는 유형도 마찬가지입니다.
같은 풀을 쓰는 엔드포인트를 쿼터보다 많이 띄우면 `ResourceLimitExceeded`가 나고, `deploy`는 그 리전을 건너뜁니다.
여러 모델을 한 리전에 동시에 띄울 때는 `--instance-types`로 유형을 나눠 줍니다.

```bash
uv run deploy.py --model tts       --instance-types ml.g6.4xlarge,ml.g5.4xlarge --regions ap-northeast-2 deploy
uv run deploy.py --model tts-small --instance-types ml.g6.2xlarge,ml.g5.2xlarge --regions ap-northeast-2 deploy
```

## 3. 호출한다

모든 엔드포인트는 `POST /invocations`에 JSON 본문을 받습니다. 모델 종류에 따라 본문 모양이 다릅니다.
`deploy.py --model <모델> --regions <리전> test`가 종류별로 한 번씩 호출해 보여 줍니다.

### 텍스트: `nano`, `mini`

요청 본문은 OpenAI chat completions 형식 그대로입니다.

```json
{
  "model": "Raon-1-mini",
  "messages": [{"role": "user", "content": "환불 규정을 세 문장으로 안내해줘."}],
  "max_tokens": 600,
  "temperature": 0.1,
  "presence_penalty": 1.5
}
```

```bash
python examples/invoke.py --region us-east-2 --model mini
```

[`examples/invoke.py`](examples/invoke.py)에 일반 호출, 스트리밍, 도구 호출이 들어 있습니다.

- `model` 값은 nano가 `Raon-1-nano`, mini가 `Raon-1-mini`입니다.
- 응답의 `message.reasoning`에 생각 과정, `message.content`에 답이 옵니다. `max_tokens`는 둘을 합친 한도입니다.
- 권장 샘플링: 일반 대화는 `temperature 0.1`에 `presence_penalty 1.5`, 코드·에이전트는 `temperature 1.0`에 `presence_penalty 0`.
- 일반 호출(`InvokeEndpoint`)은 60초 안에 답이 끝나야 합니다. 긴 답은 스트리밍(`InvokeEndpointWithResponseStream`)으로 받습니다.
- 기동 후 첫 요청은 5~7초 걸립니다. 모델의 연산 커널이 첫 추론 때 컴파일되기 때문입니다. 시연 전에 아무 질문이나 한 번 보내 둡니다.

#### 생각의 양 조절

Raon-1은 답하기 전에 생각을 먼저 씁니다.

- **mini**는 요청에 `"reasoning_effort"`를 넣어 여섯 단계로 조절합니다: `none`(생각 끔), `low`, `medium`, `high`(기본), `xhigh`, `max`. 다른 값은 400 오류입니다.
- **nano**는 켜고 끄기만 됩니다: `{"chat_template_kwargs": {"enable_thinking": false}}`. `reasoning_effort`는 무시됩니다.
- 생각이 길어 `max_tokens`에 걸리면 답 없이 끝납니다(`finish_reason`이 `length`). 단계별 정답률과 토큰 사용량은 아래 측정값을 봅니다.

```json
{"model": "Raon-1-mini", "messages": [{"role": "user", "content": "..."}], "reasoning_effort": "low", "max_tokens": 4000}
```

### 음성 언어 모델: `speech`, `axk2`

엔드포인트 하나가 두 가지 본문을 받습니다. 컨테이너가 본문을 보고 vLLM-Omni의 해당 경로로 넘깁니다.

| 본문 | 하는 일 | 응답 |
|---|---|---|
| `{"input": "읽을 문장"}` | 음성 합성. `"ref_audio"`(data URL)를 넣으면 그 목소리로 읽음 | `audio/wav`, 24kHz |
| `{"messages": [...]}` | 음성 인식, 음성 질문 응답, 오디오에 대한 질문 | chat completions JSON |

```python
audio = {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + b64}}

# 음성 인식: 오디오와 글로 쓴 지시
{"messages": [{"role": "user", "content": [audio, {"type": "text", "text": "Transcribe the audio into text."}]}]}

# 음성 질문: 오디오만 보냄. 답은 글로 옴
{"messages": [{"role": "user", "content": [audio]}]}

# 음성 합성 스트리밍: InvokeEndpointWithResponseStream으로 16비트 PCM(24kHz)을 받음
{"input": "읽을 문장", "stream": true, "response_format": "pcm"}
```

```bash
python examples/speech.py --region ap-northeast-1 --model speech
```

- 기동 후 첫 요청은 오래 걸립니다(첫 음성 합성이 Raon-Speech에서 18초, A.X-K2에서 60초 이상). 시연 전에 종류별로 한 번씩 보내 둡니다.
- 두 모델 모두 문장이 다 만들어진 뒤에 음성을 보냅니다. `"stream": true`로 받아도 첫 음성까지의 시간은 전체 생성 시간과 거의 같습니다. vLLM-Omni에는 생성 중에 내보내는 구성(`raon_async_chunk.yaml`)이 있지만, 이 빌드에서는 요청을 받고도 음성을 돌려주지 않아 넣지 않았습니다.
- `axk2`는 KRAFTON이 제공한 96GB 단일 GPU 프로파일대로 한 번에 요청 하나를 처리합니다. 문맥 길이는 4,096토큰입니다.
- 목소리 복제(`ref_audio`)와 SpeechChat의 `speaker_audio`는 KRAFTON 문서의 형식대로 넣어 두었고, 이번 검증에서는 호출해 보지 않았습니다. 필요한 화자 인코더는 이미지에 들어 있습니다.

### 전이중 대화: `speechchat`

Raon-SpeechChat은 사용자의 말을 들으면서 동시에 말하는 모델입니다. 이 엔드포인트는 그 동작을 **요청·응답 한 번**으로 돌립니다.
사용자 음성을 보내면 모델이 그것을 프레임 단위로 들으며 낸 음성(맞장구, 답변)을 통째로 돌려줍니다.

```json
{"audio": "<base64 wav>", "response_seconds": 8, "system_prompt": "You are engaging in real-time conversation."}
```

응답: `audio`(base64 WAV, 24kHz), `text`(모델이 한 말), `first_speech_seconds`, `rtf`(처리 시간 ÷ 음성 길이), `text_events`(시각별 단어).

- `response_seconds`만큼 무음을 뒤에 붙여 모델이 답을 마칠 시간을 줍니다.
- 실시간 양방향 통화가 아닙니다. 아래 측정값의 처리 속도를 먼저 보세요.

```bash
python examples/others.py --region us-east-2 --model speechchat
```

### 음성 합성: `tts`, `tts-small`

참조 음성의 목소리로 영어 문장을 읽습니다. 참조 음성과 그 내용을 함께 보냅니다.

```json
{"text": "Your order has shipped.", "ref_audio": "<base64 wav>", "ref_text": "참조 음성이 말한 문장"}
```

응답은 `audio/wav`(16kHz)입니다. `"response_format": "json"`을 넣으면 음성(base64)과 처리 시간을 JSON으로 받습니다.
참조 음성은 3~10초가 적당하고 22초를 넘으면 안 됩니다.

### 이미지·텍스트 임베딩: `vision`

```json
{"images": ["<base64 이미지>"], "texts": ["a photo of a cat", "a photo of a dog"]}
```

응답: `image_embeddings`, `text_embeddings`(각 1,152차원), 둘 다 보냈으면 `probs`(이미지마다 텍스트별 확률).
이미지만 또는 텍스트만 보내도 됩니다. 한 요청에 이미지 수십 장을 넣을 수 있습니다.

```bash
python examples/others.py --region ap-northeast-2 --model vision --image photo.jpg
```

## 측정값

모두 이 저장소의 `tools/`로 SageMaker 엔드포인트를 거쳐 잰 값입니다(2026-12-02~03). 왕복 시간이 포함돼 있습니다.

### 텍스트: 서빙 성능

| | nano (`ml.g6.4xlarge`, L4 24GB) | mini (`ml.g7e.4xlarge`, Blackwell 96GB) |
|---|---|---|
| 첫 토큰까지 | 0.22초 | 0.26초 |
| 단일 요청 | 초당 48토큰 | 초당 112토큰 |
| 동시 16건 합산 | 초당 570토큰 | 초당 670토큰 |
| 동시 64건 합산 | 초당 1,341토큰 | 초당 1,599토큰 |
| 동시 64건 지연 p95 (256토큰 출력) | 12.5초 | 10.6초 |
| 입력 5만 7천 토큰 읽기 | 12.7초 | 5.5초 |

동시 64건까지 오류는 없었고 처리량이 계속 늘었습니다. 한계점은 재지 않았습니다.

mini의 추측 디코딩(DFlash2 초안 모델)은 띄우지 못했습니다. `ml.g7e`(96GB)에서 네 번 GPU를 잡았지만 매번 KV 캐시를 잡는 단계에서 메모리 부족으로 엔진이 멈췄습니다(메모리 사용률 0.85·0.70, KV 캐시 16GiB·4GiB 고정). 그래서 배포 대상에서 뺐고 속도 향상은 재지 못했습니다.

### 텍스트: 한국어 지식 (CLIcK)

전체 1,995문제:

| 설정 | nano | mini |
|---|---|---|
| 생각 끔 | 52.0% · 문제당 79토큰 | 75.0% · 문제당 47토큰 |
| 생각 켬 (mini는 기본 강도 `high`, 한도 12,000토큰) | 60.8% · 문제당 3,048토큰 | 78.0% · 문제당 3,158토큰 |
| 생각 켬, 답이 나온 문제만 | 70.2% | 91.6% |
| 생각 켬, 한도에서 잘린 문제 | 268문제 (13.4%) | 297문제 (14.9%) |

mini의 추론 강도별 (고정 표본 300문제, 한도 12,000토큰):

| `reasoning_effort` | 정답률 | 답이 나온 문제만 | 한도에서 잘린 문제 | 문제당 토큰 (평균 / 중앙값) |
|---|---|---|---|---|
| `none` | 76.0% | 76.0% | 0문제 (0.0%) | 46 / 4 |
| `low` | 87.3% | 87.9% | 2문제 (0.7%) | 1,084 / 258 |
| `medium` | 85.0% | 90.4% | 18문제 (6.0%) | 2,126 / 447 |
| `high` (기본) | 85.0% | 92.7% | 25문제 (8.3%) | 2,451 / 533 |
| `xhigh` | 80.7% | 92.0% | 37문제 (12.3%) | 2,924 / 647 |

- 답이 안 나온 문제는 오답으로 셉니다. 강도를 올리면 답한 문제는 더 잘 맞히지만, 생각이 한도를 넘겨 답 없이 끝나는 문제가 늘어 전체 정답률은 `low`가 가장 높았습니다.
- 표본이 300문제라 단계 사이 1~2%p 차이는 오차 범위일 수 있습니다.
- 프롬프트는 이 저장소의 것(보기 A~E, 마지막 줄 "정답: X")이고 temperature는 0.7입니다. 모델 카드의 수치와는 조건이 달라 직접 비교할 수 없습니다.

### 음성 언어 모델

| | Raon-Speech 9B (`ml.g6e.xlarge`, L40S 48GB, 도쿄) | A.X-K2 Raon-Speech 21B (`ml.g7e.2xlarge`, Blackwell 96GB, us-east-2) |
|---|---|---|
| 한국어 음성 인식, 글자 오류율 (Zeroth-Korean) | 3.76% · 457문장 | 2.93% · 457문장 |
| 영어 음성 인식, 단어 오류율 (LibriSpeech test-clean) | 1.65% · 300문장 | 1.84% · 300문장 |
| 음성 인식 지연 (중앙값, 한국어) | 1.7초 | 2.4초 |
| 한국어 음성 객관식 정답률 (KVoiceBench OpenBookQA) | 73.7% · 445문항 중 28문항은 답 없음 (답한 문항만 78.7%) | 52.5% · 200문항 중 61문항은 답 없음 (답한 문항만 75.5%) |
| 영어 음성 객관식 정답률 (VoiceBench OpenBookQA) | 84.8% · 455문항 중 20문항은 답 없음 (답한 문항만 88.7%) | 70.7% · 150문항 중 27문항은 답 없음 (답한 문항만 86.2%) |
| 음성 합성, 처리 시간 ÷ 음성 길이 (한국어 / 영어) | 0.63 / 0.67 | 0.96 / 1.05 |
| 음성 합성, 첫 음성까지 (한국어 / 영어, 중앙값) | 5.0초 / 2.1초 | 6.0초 / 3.5초 |
| 합성 음성 재인식, 한국어 글자 오류율 | 5.6% | 6.4% |
| 합성 음성 재인식, 영어 단어 오류율 | 2.7% | 3.4% |

- 음성 인식: 지시문 "Transcribe the audio into text."와 함께 보냈습니다. 한국어는 띄어쓰기를 뺀 글자 오류율이고, 숫자 표기 차이("이천 십 이 년" 대 "2012년")가 오류로 잡힙니다. 영어는 Whisper의 영어 정규화를 거쳤습니다.
- 음성 객관식: 질문과 보기 네 개를 음성으로만 주고 답은 글로 받습니다(최대 256토큰). 응답에서 보기 기호를 규칙으로 찾고, 찾지 못하면 오답입니다. A.X-K2는 풀이를 길게 쓰다가 256토큰에서 끊겨 보기를 고르지 못한 문항이 많았습니다. `max_tokens`를 늘리면 달라질 수 있으나 재지 않았습니다.
- 음성 합성: 100문장씩, 동시 1건. 재인식은 생성된 음성을 Whisper large-v3로 받아써 입력 문장과 비교한 값이라 Whisper 자체의 오류가 섞여 있습니다.
- A.X-K2는 한 번에 요청 하나를 처리하는 프로파일이라 객관식 문항당 10초 안팎이 걸렸습니다. 그래서 객관식은 앞에서부터 한국어 200문항, 영어 150문항만 쟀습니다.

### 전이중 대화 (Raon-SpeechChat 9B)

| | `ml.g6e.4xlarge` (L40S 48GB) |
|---|---|
| 처리 시간 ÷ 음성 길이 | 3.11 (최대 3.18) |
| 질문이 끝난 시점부터 답변 시작까지 | 중앙값 -0.56초, 95%가 +0.16초 이내 |
| 질문당 맞장구 | 1.7회 |
| 응답한 질문 | 30 / 30 |

- VoiceBench commoneval의 영어 음성 질문 57건을 보냈습니다. 답변 시작 시점은 그중 30건에서 쟀고, 맞장구("uh-huh")는 답변으로 치지 않았습니다.
- **처리 시간이 음성 길이의 3배라 실시간 통화에는 쓸 수 없습니다.** 이 엔드포인트는 Raon-Speech 저장소의 `RaonPipeline.duplex`(PyTorch)를 그대로 돌립니다. KRAFTON의 실시간 데모는 별도 런타임(`Raon-SpeechChat-Demo`)을 씁니다.
- 대부분 질문에 맞는 답을 했지만, 질문과 무관한 잡담으로 이어진 경우도 있었습니다.

### 음성 합성 (Raon-OpenTTS)

| | 0.3B (`ml.g6.2xlarge`, L4) | 1B (`ml.g6.4xlarge`, L4) |
|---|---|---|
| 처리 시간 ÷ 음성 길이 (서버 측) | 0.67 | 2.30 |
| 요청당 지연 (중앙값 / p95) | 2.9초 / 4.9초 | 10.3초 / 20.3초 |
| 합성 음성 재인식, 단어 오류율 | 4.7% | 4.8% |

- LibriSpeech test-clean 99문장을, 같은 화자의 다른 발화(3~10초)를 참조 음성으로 삼아 합성했습니다. 서울 리전에서 띄웠습니다.
- 구두점이 없는 LibriSpeech 원문을 그대로 넣었고 화자 유사도는 재지 않았습니다. 논문의 수치(Seed-TTS-Eval WER 1.8%)와는 조건이 다릅니다.
- 1B는 L4에서 실시간보다 느립니다. 더 빠른 GPU에서는 재지 않았습니다.

### 이미지·텍스트 임베딩 (Raon-VisionEncoder)

| 제로샷 분류 | 1순위 정답률 | 5순위 안 | 처리량 |
|---|---|---|---|
| Oxford-IIIT Pet 시험 세트 (3,669장, 37개 품종) | 94.3% | 99.8% | 초당 69장 |
| CIFAR-100 시험 세트 (10,000장, 100개 분류, 32×32) | 86.6% | 97.9% | 초당 127장 |

- `ml.g6.2xlarge`(L4), 서울 리전, 동시 4건. 분류 이름을 "a photo of a {이름}" 문장으로 바꿔 텍스트 임베딩을 만들고 이미지 임베딩과 가장 가까운 것을 골랐습니다(Pet은 ", a type of pet."을 붙임).
- GPU 메모리는 2.1GiB를 썼습니다.

## 명령

| 명령 | 하는 일 |
|---|---|
| `regions` | 리전별 인스턴스 제공 여부, 시간당 요금, 내 쿼터. `--regions`가 없으면 모든 리전 |
| `prepare` | 엔드포인트를 뺀 전부를 준비. 여러 리전을 동시에 진행. `--rebuild`로 이미지 재빌드 |
| `deploy` | 리전을 순서대로 돌며 배포. `--rounds N`, `--wait-minutes M` |
| `status` | 리전별로 가중치, 이미지, 등록, 엔드포인트 상태 |
| `test` | 모델 종류에 맞는 시험 요청. 결과 음성은 `out/`에 저장 |
| `logs` | 컨테이너 기동 과정의 주요 줄과 로그 끝부분 |
| `down` | 엔드포인트 삭제 (과금 중단) |
| `destroy` | 그 리전에 만든 것을 전부 삭제. `--roles`를 붙이면 IAM 역할도 삭제 |

공통 옵션은 `--profile`, `--regions`, `--model`, `--instance-types`이고 명령 앞에 씁니다.

## 서빙 이미지 세 가지

| 이미지 (ECR) | 모델 | 안에 든 것 |
|---|---|---|
| `raon-vllm` | `nano` `mini` | Ubuntu 24.04, CUDA 13.0 컴파일러, KRAFTON vLLM 포크(`raon` 브랜치) |
| `raon-omni` | `speech` `axk2` | vLLM 0.20.0 공식 이미지, KRAFTON vLLM-Omni(`feat/axk2_raon_speech`, 커밋 `7bcaf21`), `/invocations`를 OpenAI 경로로 넘기는 프록시 |
| `raon-torch` | `speechchat` `tts` `tts-small` `vision` | PyTorch, KRAFTON의 Raon-Speech·Raon-OpenTTS 코드, FastAPI 서버 |

- 가중치는 이미지에 넣지 않고 S3에 둡니다. 엔드포인트가 뜰 때 SageMaker가 `/opt/ml/model`로 내려받습니다.
- 엔드포인트는 네트워크 차단 상태로 뜹니다. 컨테이너는 외부로 나갈 수 없습니다. 실행 중에 Hugging Face에서 받아 오던 보조 모델(화자 인코더, 보코더, 토크나이저)은 빌드할 때 이미지에 넣습니다.
- 엔드포인트 역할은 이 저장소가 만든 S3 경로와 이미지, 로그에만 접근합니다.

## 만들어지는 것

| 자산 | 이름 | 비고 |
|---|---|---|
| S3 버킷 | `sagemaker-<리전>-<계정>` | 없으면 만들고 퍼블릭 접근을 차단 |
| 가중치 | `s3://<버킷>/raon/<모델>/weights/<리비전>/` | 4.5GB(vision)부터 42GB(axk2)까지 |
| 서빙 이미지 | ECR `raon-vllm`, `raon-omni`, `raon-torch` | 쓰는 모델의 것만 만듦 |
| 빌드 | CodeBuild `raon-build` | |
| 모델 패키지 그룹, 모델, 엔드포인트 구성, 엔드포인트 | `raon-1-nano`, `raon-1-mini`, `raon-speech-9b`, `ax-k2-raon-speech-21b`, `raon-speechchat-9b`, `raon-opentts-1b`, `raon-opentts-0-3b`, `raon-vision-encoder` | |
| IAM 역할 | `raon-sagemaker-execution-role`, `raon-codebuild-role` | 계정 전체에서 하나씩 |

## 문제가 생겼을 때

| 증상 | 원인 | 할 일 |
|---|---|---|
| `InsufficientInstanceCapacity` | 그 리전에 지금 빈 GPU가 없음 | 설정 문제가 아닙니다. 리전을 추가하거나 `--rounds`를 늘립니다 |
| `ResourceLimitExceeded` ... `for endpoint usage` | 다른 엔드포인트의 인스턴스 풀이 그 유형의 쿼터를 차지하고 있음 | 다른 엔드포인트를 내리거나 `--instance-types`로 그 유형을 뺍니다 |
| `none of ... is both offered and within quota here` | 그 리전에서 인스턴스를 안 팔거나 쿼터가 0 | `regions`로 확인하고 쿼터 증액을 요청합니다 |
| 엔드포인트가 `Creating`인데 지워지지 않음 | SageMaker가 생성 중 삭제를 막음 | `InService`나 `Failed`가 될 때까지 기다린 뒤 `down` |
| 시험 요청이 60초 뒤 끊김 (`timed out`) | 기동 후 첫 요청은 커널 컴파일로 오래 걸림. A.X-K2의 첫 음성 합성이 60초를 넘겼음 | `test`가 스스로 다시 시도합니다. 직접 호출할 때도 한 번 더 보냅니다 |
| 60초 뒤 호출이 끊김 | 일반 호출의 시간 제한 | 스트리밍으로 호출합니다 |
| 답이 중간에 끊기고 `finish_reason`이 `length` | 생각이 길어 `max_tokens`를 다 씀 | mini는 `reasoning_effort`를 낮추고, nano는 생각을 끄거나 `max_tokens`를 늘립니다 |
| `CUDA_ERROR_INVALID_CLUSTER_SIZE` | mini를 Hopper 이전 GPU(L40S 등)에 올림 | mini는 `ml.g7e`에서만 씁니다 |
| `raon1_nano/mhc.py`에서 오류 | nano를 T4(`ml.g4dn`)에 올림 | 인스턴스 목록에 `g4dn`을 넣지 않습니다 |
| `Could not find nvcc` 또는 `curand.h` | `raon-vllm` 이미지에서 CUDA 컴파일러가 빠짐 | `containers/vllm/Dockerfile`의 CUDA 설치 단계를 지우지 않습니다 |
| mini에 추측 디코딩(`--spec-method dflash`)을 켜면 `CUDA out of memory` | KV 캐시를 잡는 단계에서 96GB를 넘김. 메모리 사용률 0.85·0.70, KV 캐시 16GiB·4GiB 고정 모두 실패 | 켜지 않은 상태가 기본입니다. 초안 모델은 가중치 옆 `dflash2/`에 복사돼 있으니, 시험하려면 `deploy.py`의 mini `RAON_EXTRA_ARGS`에 플래그를 더합니다 |
| `Failed to align Raon tokenizer special tokens` (`speech`) 또는 `weights were not initialized from checkpoint: audio_tokenizer...` (`axk2`) | `raon-omni` 이미지의 transformers가 5.6에서 최신판으로 올라감 | `containers/omni/Dockerfile`의 버전 고정을 지우지 않습니다 |
| `size mismatch for ... text_embed` (`tts`) | 공개된 `vocab.txt`(5,559자)가 체크포인트(5,555자)보다 김 | 서버가 체크포인트 크기에 맞춥니다. `containers/torch/server.py`의 해당 부분을 지우지 않습니다 |
| `TorchCodec is required` (`tts`) | 최신 torchaudio가 파일 읽기를 TorchCodec에 넘김 | 서버가 libsndfile로 읽게 바꿔 둡니다 |

기동 중 실패하면 `logs` 명령이 원인이 되는 줄을 보여 줍니다.

## 정리

```bash
uv run deploy.py --model mini --regions us-east-2 down
uv run deploy.py --regions us-east-2,us-west-2,us-east-1 destroy --roles
```

`destroy`는 모든 모델의 자산을 지웁니다. 버킷은 이 스크립트가 만들었고 비어 있을 때만 지웁니다.

## 파일

- `deploy.py` — 위 명령 전부. 모델별 설정(인스턴스 목록, 리비전, 서버 인자)은 파일 위쪽 `MODELS`에 있습니다
- `containers/buildspec.yml` — CodeBuild가 실행하는 절차 (가중치 복사, 이미지 빌드)
- `containers/vllm/` — Raon-1 nano·mini 서빙 이미지
- `containers/omni/` — 음성 언어 모델 서빙 이미지와 프록시
- `containers/torch/` — 전이중 대화, OpenTTS, VisionEncoder 서버
- `examples/invoke.py` `examples/speech.py` `examples/others.py` — 호출 예제
- `examples/samples/` — 시험용 음성 세 개 (출처와 라이선스는 `SOURCES.md`)
- `tools/bench.py` — 텍스트 모델의 서빙 성능과 CLIcK 측정
- `tools/bench_audio.py`, `tools/fetch_data.py` — 음성·이미지 모델 측정과 공개 데이터 준비
