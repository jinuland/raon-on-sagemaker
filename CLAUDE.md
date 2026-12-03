# Raon on SageMaker

KRAFTON Raon 모델을 SageMaker 실시간 엔드포인트로 올리는 저장소. 사람용 설명과 측정값은 `README.md`, 모든 동작은 `deploy.py` 하나에 있다.

## "○○ 띄워줘"라고 하면

1. 모델 키를 정한다: `nano` `mini` `speech` `axk2` `speechchat` `tts` `tts-small` `vision` (`deploy.py`의 `MODELS`).
2. `uv run deploy.py --profile <프로파일> --model <키> regions` 로 쿼터가 있는 리전을 본다. 프로파일을 모르면 `~/.aws/config`를 본다.
3. `uv run deploy.py --profile <프로파일> --model <키> --regions <리전1,리전2,...> deploy --rounds 3` 을 백그라운드로 돌린다. 준비(가중치 복사, 이미지 빌드)에 5~25분, 엔드포인트 생성에 5~20분 걸린다.
4. 끝나면 스크립트가 시험 요청 결과를 출력한다. 리전, 인스턴스 유형, 시간당 요금을 알린다.
5. 엔드포인트는 떠 있는 동안 과금된다. 띄워 둘지 내릴지 사용자가 말하지 않았으면 묻는다. 내릴 때는 `down`.

리전 순서는 그때 물량이 있는 곳부터다. 2026-12 기준으로 미국 업무 시간에는 미국 리전이 자주 막혔고 서울(`ap-northeast-2`)과 도쿄(`ap-northeast-1`)에서 잡혔다.

## 실패했을 때 먼저 볼 것

- `no GPU capacity`: 설정 문제가 아니다. 리전을 더 넣거나 `--rounds`를 늘린다.
- `quota: ... ResourceLimitExceeded`: 다른 엔드포인트의 인스턴스 풀이 그 유형의 쿼터를 차지하고 있다. `--instance-types`로 유형을 나누거나 다른 엔드포인트를 내린다.
- `did not pass the ping health check`: 컨테이너가 기동 중 죽었다. `logs` 명령으로 원인 줄을 본다. 지금까지 나온 원인과 해결은 README의 "문제가 생겼을 때" 표에 있다.
- `Creating` 엔드포인트는 삭제할 수 없다. `InService`나 `Failed`가 될 때까지 기다린다. 기동에 실패하는 컨테이너는 시간 초과(25~40분)까지 인스턴스를 붙잡고 과금되므로, 이미지를 고쳤으면 다음 시도 전에 `prepare`로 다시 등록됐는지 확인한다.
- AWS 로그인(SSO)이 만료되면 새 명령이 `TokenRetrievalError`로 실패한다. 엔드포인트가 떠 있으면 사용자에게 바로 알린다.

## 바꿀 때

- 모델의 인스턴스 목록, 리비전, 서버 환경 변수는 `deploy.py`의 `MODELS`, 이미지의 빌드 인자는 `IMAGES`.
- `containers/<이미지>/`를 고치면 `prepare --rebuild`로 이미지를 다시 빌드한다. 등록은 이미지 다이제스트와 환경 변수가 달라지면 다음 `prepare`/`deploy` 때 자동으로 다시 된다. 이미 떠 있는 엔드포인트에는 반영되지 않으므로 `down` 후 `deploy`.
- `containers/omni/Dockerfile`의 transformers 버전 고정, `containers/vllm/Dockerfile`의 CUDA 컴파일러, `containers/torch/server.py`의 OpenTTS 보정 두 가지는 지우면 기동이 깨진다. 이유는 각 파일의 주석에 있다.
- 엔드포인트는 네트워크 차단 상태다. 실행 중에 무언가를 내려받는 코드는 동작하지 않으니, 필요한 파일은 이미지 빌드 단계에서 넣는다.

## 지킬 것

- 엔드포인트를 만드는 것은 과금이다. 사용자가 띄우라고 했을 때만 만든다.
- `destroy`는 그 리전의 모든 모델 자산(가중치 포함)을 지운다. `--roles`는 다른 리전에서 쓰는 역할까지 지운다. 사용자가 지우라고 했을 때만 쓴다.
- 음성 모델 다섯 개는 CC BY-NC 4.0이다. 상용 용도를 묻는 사람에게는 이 점을 먼저 알린다.
