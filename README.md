# Qwen3-VL GUI Grounding

학습과 평가에 필요한 코드와 설정을 포함합니다. 베이스 모델과 데이터셋은 별도로 준비하세요.

## ScreenSpot-V2 GRPO

프로젝트 루트에 `Qwen3-VL-4B-Instruct/`를 두고, ScreenSpot-V2 어노테이션과 원본 이미지를 `datasets/screenspot-v2/raw/`에 준비합니다. EasyR1의 GPU 의존성은 [EasyR1 설치 안내](easyr1/README.md)를 참고해 `easyr1/.venv-easyr1/`에 설치합니다.

```bash
easyr1/.venv-easyr1/bin/python easyr1/tools/prepare_screenspot_v2.py
bash easyr1/examples/qwen3_vl_4b_screenspot_v2_grpo.sh
```

평가하려는 체크포인트의 `actor` 디렉터리를 EasyR1의 `scripts/model_merger.py --local_dir`에 전달해 Hugging Face 형식으로 변환합니다. 아래 vLLM 스크립트는 기본 설정대로 학습한 step 60과 213 경로를 사용합니다.

## ScreenSpot-Pro SFT

[공식 ScreenSpot-Pro 데이터셋](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro)의 `annotations/`와 `images/`를 `datasets/screenspot-pro/raw/` 아래에 둡니다. 프로젝트 루트에서 SFT 환경을 활성화하고 실행합니다.

```bash
source .venv-qwen-sft/bin/activate
data="$PWD/datasets/screenspot-pro"
sft="$PWD/qwen3-vl-src/qwen-vl-finetune"

python easyr1/tools/prepare_screenspot_pro.py
python "$sft/tools/prepare_groundcua_sft.py" \
  --input "$data/easyr1/train.parquet" \
  --output "$data/sft/train.jsonl" \
  --dataset ScreenSpot-Pro --strict

GROUND_CUA_SFT_JSONL="$data/sft/train.jsonl" \
  OUTPUT_DIR="$sft/output/screenspot-pro-qwen3-vl-4b-sft-zero3" \
  bash "$sft/scripts/sft_qwen3_4b_groundcua_full.sh"
```

기존 ScreenSpot-V2 GRPO와 같은 방식으로 시드 42에서 지시문 행을 섞어 90/10으로 나눕니다. Pro의 픽셀 `[x1,y1,x2,y2]`를 이미지 크기로 정규화해 `0~1000` 좌표와 중심점을 저장합니다. 같은 스크린샷이 양쪽에 등장할 수 있으므로 `easyr1/manifest.json`에 중복 스크린샷 수를 기록합니다.

학습 체크포인트를 vLLM의 포트 8002에서 `screenspot-pro-sft`라는 이름으로 서빙한 뒤, 내부 검증 점수를 계산합니다.

```bash
python scripts/eval_groundcua_val.py \
  --parquet datasets/screenspot-pro/easyr1/validation.parquet \
  --benchmark ScreenSpot-Pro-internal-val --model screenspot-pro-sft \
  --temperature 0 --output-root results/screenspot-pro --run-name screenspot-pro-sft
```

## GroundCUA SFT

GroundCUA의 `instruction_tuning.tar.gz`, `data/`, `images/`를 `datasets/groundcua/` 아래에 준비합니다. `uv`를 설치한 환경에서 아래 명령을 실행합니다.

```bash
bash scripts/setup_qwen_sft_venv.sh
bash scripts/prepare_groundcua_4b.sh
source .venv-qwen-sft/bin/activate
bash qwen3-vl-src/qwen-vl-finetune/scripts/sft_qwen3_4b_groundcua_full.sh
```

GroundCUA 학습과 체크포인트 평가를 한 번에 실행하려면 데이터 준비 후 `bash scripts/groundcua_4b_pipeline.sh`를 사용합니다. 이 파이프라인은 프로젝트 루트의 `.venv-vllm/`과 `.venv-text-eval/`도 사용합니다.

## 평가 환경

프로젝트 루트의 `.venv-vllm/`에 vLLM을 설치합니다. 별도의 평가 환경은 아래처럼 준비합니다.

```bash
python -m venv .venv-text-eval
.venv-text-eval/bin/python -m pip install -r scripts/requirements-text-eval.txt
```

평가 스크립트는 실행할 때 결과 디렉터리를 생성합니다.

# Benchmark 실행 방법

이 프로젝트에서는 GUI specialization 전후의 general capability 변화를 확인하기 위해 Text benchmark와 VLM benchmark를 사용한다.

현재 사용하는 benchmark는 다음과 같다.

* Text

  * IFEval
  * MMLU-Pro
  * AIME-25
* VLM

  * MMMU-Pro

모든 최종 benchmark는 `temperature=0`으로 실행한다.

## 1. vLLM 서버 실행

먼저 평가할 checkpoint의 vLLM 서버를 실행한다.

Base:

```bash
./vLLM-scripts/serve_base.sh
```

ScreenSpot-V2 GRPO step 60:

```bash
./vLLM-scripts/serve_screenspot_v2_step60.sh
```

ScreenSpot-V2 GRPO step 213:

```bash
./vLLM-scripts/serve_screenspot_v2_step213.sh
```

모든 서버는 benchmark 코드에서 동일하게

```text
Qwen/Qwen3-VL-4B-Instruct
```

라는 model name으로 접근할 수 있도록 구성되어 있다.

기본 API 주소는 다음과 같다.

```text
http://127.0.0.1:8002/v1
```

---

## 2. Text benchmark 실행

Text benchmark는 다음 3개를 사용한다.

* IFEval
* MMLU-Pro
* AIME-25

한 번에 실행하려면:

```bash
./run_selected_temp0.sh <run-name>
```

예를 들어 Base 모델은:

```bash
./run_selected_temp0.sh base-temp0
```

ScreenSpot-V2 step 60은:

```bash
./run_selected_temp0.sh screenspot-v2-step60-temp0
```

ScreenSpot-V2 step 213은:

```bash
./run_selected_temp0.sh screenspot-v2-step213-temp0
```

각 결과는 benchmark별로 다음 위치에 저장된다.

```text
easy/ifeval/results/<run-name>/
hard/mmlu-pro/results/<run-name>/
extreme/aime-25/results/<run-name>/
```

각 결과 폴더에는 다음 파일이 생성된다.

```text
generations.jsonl
metadata.json
summary.json
summary.md
```

`metadata.json`과 `summary.json`에는 실제 사용한 generation configuration이 기록되며, 최종 실험에서는 `temperature=0`인지 확인한다.

---

## 3. MMMU-Pro VLM benchmark 실행

MMMU-Pro는 GUI specialization 이후에도 일반적인 Vision-Language reasoning capability가 유지되는지를 확인하기 위해 사용한다.

Dataset은 최초 실행 시 자동으로 다운로드되며 이후 Base / step60 / step213 평가에서 동일한 dataset을 재사용한다.

Dataset 저장 위치:

```text
datasets/mmmu-pro/
```

Benchmark 코드:

```text
VLM-benchmark/mmmu-pro/
```

### Dataset 준비만 확인

```bash
python VLM-benchmark/mmmu-pro/run.py --prepare-only
```

Dataset의 sample 수, 저장 위치, 최대 image 수 등을 확인할 수 있다.

### Smoke test

전체 benchmark 전에 3개 sample만 실행할 수 있다.

```bash
python VLM-benchmark/mmmu-pro/run.py \
  --base-url http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --temperature 0 \
  --limit 3 \
  --concurrency 1 \
  --run-name mmmu-pro-smoke-temp0
```

### 전체 benchmark

Base:

```bash
python VLM-benchmark/mmmu-pro/run.py \
  --base-url http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --temperature 0 \
  --run-name base-temp0
```

ScreenSpot-V2 step 60:

```bash
python VLM-benchmark/mmmu-pro/run.py \
  --base-url http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --temperature 0 \
  --run-name screenspot-v2-step60-temp0
```

ScreenSpot-V2 step 213:

```bash
python VLM-benchmark/mmmu-pro/run.py \
  --base-url http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --temperature 0 \
  --run-name screenspot-v2-step213-temp0
```

결과는 다음 위치에 저장된다.

```text
VLM-benchmark/mmmu-pro/results/<run-name>/
```

예:

```text
VLM-benchmark/mmmu-pro/results/base-temp0/
VLM-benchmark/mmmu-pro/results/screenspot-v2-step60-temp0/
VLM-benchmark/mmmu-pro/results/screenspot-v2-step213-temp0/
```

MMMU-Pro의 Qwen3-VL-8B-Instruct Technical Report 기준 점수는 `55.9`이며, 이 값은 reference로 기록한다.

현재 실험은 모든 checkpoint를 동일한 `temperature=0` 조건에서 비교하는 것을 우선하므로, 논문 점수와의 절대 비교보다는 Base 대비 checkpoint의 상대적인 성능 변화를 주로 본다.

---

## 4. Benchmark 결과 확인

모든 benchmark 결과는 `run-name`을 기준으로 자동 집계할 수 있다.

다음 스크립트를 실행한다.

```bash
./show_benchmarker_table.sh
```

이 스크립트는 내부적으로

```text
scripts/show_benchmark_table.py
```

를 실행한다.

결과는 각 benchmark의 `results/<run-name>/summary.json`을 자동으로 읽어 table 형태로 출력한다.

예:

```text
| Run | IFEval | MMLU-Pro | AIME-25 | MMMU-Pro (VLM) | Text Avg |
| --- | ---: | ---: | ---: | ---: | ---: |
| base-temp0 | ... | ... | ... | ... | ... |
| screenspot-v2-step60-temp0 | ... | ... | ... | ... | ... |
| screenspot-v2-step213-temp0 | ... | ... | ... | ... | ... |
```

따라서 새로운 checkpoint를 평가할 때는 동일한 `run-name`으로 각 benchmark를 실행하면 된다.

예를 들어

```text
screenspot-v2-step60-temp0
```

이라는 run name으로 IFEval, MMLU-Pro, AIME-25, MMMU-Pro를 모두 실행하면 `show_benchmarker_table.sh`가 해당 결과들을 하나의 행으로 묶어서 보여준다.

---

## 5. 권장 실행 순서

각 checkpoint에 대해 다음 순서로 평가한다.

```text
1. 해당 checkpoint의 vLLM 서버 실행
2. Text benchmark 실행
3. MMMU-Pro 실행
4. 서버 종료
5. 다음 checkpoint 서버 실행
6. 동일한 방식으로 반복
7. show_benchmarker_table.sh 실행
```

예를 들어 Base 평가:

```bash
./vLLM-scripts/serve_base.sh
```

다른 terminal에서:

```bash
./run_selected_temp0.sh base-temp0

python VLM-benchmark/mmmu-pro/run.py \
  --base-url http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --temperature 0 \
  --run-name base-temp0
```

모든 checkpoint 평가가 끝난 후:

```bash
./show_benchmarker_table.sh
```

를 실행하면 전체 benchmark 결과를 한 번에 비교할 수 있다.

## Qwen3-VL SFT 환경

GroundCUA의 supervised fine-tuning(SFT)은 Qwen3-VL 공식 repository의 `qwen-vl-finetune`을 사용한다.

Qwen3-VL source는 프로젝트에 submodule로 포함한다.

```text
qwen3-vl-src/
└── qwen-vl-finetune/
```

SFT용 Python 환경은 EasyR1과 분리하여 다음 위치에 둔다.

```text
.venv-qwen-sft/
```

환경 활성화:

```bash
cd grounding_train
source .venv-qwen-sft/bin/activate
```

전체 학습 흐름은 다음과 같다.

```text
Qwen3-VL-8B-Instruct
        ↓
qwen-vl-finetune
Full-parameter GroundCUA SFT
        ↓
SFT checkpoint
        ↓
EasyR1
GroundCUA RL/GRPO
```

SFT와 RL의 dependency 충돌을 피하기 위해 `.venv-qwen-sft`와 `.venv-easyr1`은 별도로 관리한다.

# About Notifier
mail 등으로 스크립트 종료를 알기 위해서는, NOTIFY_EMAIL을 환경변수 (~/.bashrc)에 등록 후 mail 명령어로 보낼 수 있습니다.
