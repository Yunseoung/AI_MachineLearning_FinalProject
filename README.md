# Home Workout Action Recognition (squat / lunge / jumping_jack)

MediaPipe 3D 키포인트로 홈트레이닝 동작 3가지를 분류함. 제공된 베이스라인 MLP를 출발점으로 실험 3개를 거쳐 최종 모델 (1D-CNN)을 확정함.

- 입력: MediaPipe BlazePose world landmarks 33개 × (x, y, z), 30 fps, 30 프레임 (1초) 윈도우, stride 15 → 텐서 `(N, 30, 99)`
- 학습/검증: YouTube 영상 15개 (클래스당 5개, 출처는 [`data/sources.csv`](data/sources.csv)). 영상 단위로 분할함 (클래스당 train 4개, val 1개).
- 테스트: 직접 촬영한 영상 3개 (클래스당 1개, 정면). 학습 데이터와 사람, 장소, 촬영 세션이 모두 다름.
- 문서: [문제와 라벨](docs/01_problem_and_labels.md) · [실험 기록](docs/02_experiments.md) · [실패 분석과 데모](docs/03_failure_and_demo.md)

## 1. 설치 (Python 3.10)

```bash
conda create -n motion python=3.10 -y
conda activate motion
pip install -r requirements.txt
```
(또는 `conda env create -f environment.yml`.) `requirements.txt`에는 `scripts/*.py`가 import하는 패키지만 버전과 함께 적음. 영상 저장에 쓰는 ffmpeg는 `imageio-ffmpeg`에 포함되어 있어 따로 설치하지 않아도 됨. CPU만으로 실행됨. 테스트 환경은 Windows 11, torch 2.5.1+cpu.

## 2. 학습 명령

키포인트 (`data/*_keypoints/*.npz`)가 레포에 포함되어 있으므로 **영상 없이 2단계 (p2)부터 실행할 수 있음.**

모든 실험 한 번에 재현 (CPU 약 3분):
```bash
python scripts/run_all.py
```

최종 모델만 학습:
```bash
python scripts/p2_create_dataset.py --mirror --resample              # 데이터셋 (Exp 3과 같은 전처리)
python scripts/p3_train_mlp.py --exp exp3_cnn --model cnn --seed 1   # 최종 모델 → checkpoints/exp3_cnn_seed1.pth
python scripts/p5_evaluate.py --exp exp3_cnn --seeds 1               # 테스트 평가와 혼동 행렬
```

### 재실행 순서
| 순서 | 스크립트 | 하는 일 | 출력 |
|---|---|---|---|
| (p1) | `p1_create_raw_keypoints.py` | 영상에서 MediaPipe 3D 키포인트 추출. **결과가 이미 레포에 있으므로 건너뛰어도 됨.** 영상이 필요함 (YouTube는 `--download-only`로 받을 수 있음, 직접 촬영한 테스트 영상은 공개하지 않음) | `data/raw_keypoints/`, `test_keypoints/`, `spare_keypoints/`, `extra_keypoints/` |
| p2 | `p2_create_dataset.py [--mirror] [--resample]` | 영상 단위 train/val 분할, 30 프레임 윈도우 생성. `--resample`: 30 fps 리샘플링. `--mirror`: train에 좌우 반전 사본 추가 | `data/dataset/` (`X_*.npy`, `labels.json`, `preprocess.json`) |
| p3 | `p3_train_mlp.py --exp NAME --model {mlp,cnn} --seed N` | 학습. val acc가 가장 높은 epoch를 저장함 | `checkpoints/NAME_seedN.pth`, `results/runs.csv`, `results/NAME_seedN_history.csv` |
| p5 | `p5_evaluate.py --exp NAME --seeds 0 1 2` | 테스트 영상 평가 (p2와 같은 전처리를 자동으로 적용) | `results/test_runs.csv`, `results/figures/NAME_test_confusion.png` |
| p4 | `p4_predict.py --video ...` | 데모: 영상 1개에 예측 결과를 표시함 (아래 3번) | `data/demo/*.mp4` |

과제 안내의 순서 `p1_2 → p2 → p3 → p4`와 다른 점: 과제 3의 후처리 스크립트 (p1_2)는 이 프로젝트에서 쓰지 않음. 대신 필요한 전처리 (fps 통일, 좌우 반전)를 p2의 옵션으로 넣었고, 각 전처리의 효과는 실험 (Exp 1, 2)으로 확인함. 평가 스크립트 p5를 p3 뒤에 추가함.

## 3. 데모 실행 방법

영상 하나에 대해 키포인트 추출 → 최종 모델 (`exp3_cnn` seed 1) 예측 → 라벨과 확신도를 표시한 MP4 생성:
```bash
python scripts/p4_predict.py --video path/to/video.mp4 --label squat   # --label (정답)은 생략 가능
# → data/demo/video_pred.mp4
```
- 화면 표시: 예측 라벨, 클래스별 확신도 막대, 정답, 테두리 색 (초록 = 맞음, 빨강 = 틀림), 하단에 클립 전체 예측 타임라인
- 0.5초마다 그 시점을 포함하는 1초 윈도우의 softmax 평균을 표시함
- `--start/--end`로 구간을 자를 수 있음. 이미 추출한 키포인트가 있으면 `--keypoints file.npz`로 추출을 건너뜀.

제출용 데모 영상 (2분 5초)을 다시 만들기: `python scripts/p6_make_demo.py` (테스트 영상과 YouTube 원본이 로컬에 있어야 함. 영상은 레포에 올리지 않음.)

## 4. 결과 요약

시드 3개 (0, 1, 2)의 평균 ± 표준편차. test는 직접 촬영한 영상 3개의 윈도우 단위 정확도.

| 실험 | 진단 → 바꾼 것 | 모델 (파라미터) | val acc | test acc |
|---|---|---|---|---|
| Exp 0 | 제공된 베이스라인 (num_classes=3) | MLP (388,739) | 0.757 ± 0.025 | 0.785 ± 0.012 |
| Exp 1 | 왼발이 앞인 런지를 0% 맞힘 (학습 런지가 오른발 편향) → 좌우 반전 증강 | MLP | 0.913 ± 0.019 | 0.914 ± 0.097 |
| Exp 2 | 영상마다 fps가 다름 (24~60) → 30 fps 리샘플링 | MLP | 0.930 ± 0.009 | 0.924 ± 0.081 |
| **Exp 3** | seed 간 편차 큼, MLP는 시간 구조를 쓰지 않음 → **1D-CNN** | **1D-CNN (52,739)** | **0.959 ± 0.015** | **0.946 ± 0.051** |

![experiments](results/figures/fig_experiments.png)

- 최종 모델: `checkpoints/exp3_cnn_seed1.pth` (val acc가 가장 높은 seed로 선택함. test는 선택에 쓰지 않음). 구조: Conv1d(99→64, k5) → BN → ReLU → Conv1d(64→64, k5) → BN → ReLU → 시간축 평균 풀링 → Linear(64→3). Adam lr 1e-3, batch 16, 30 epoch.
- 베이스라인 대비 test 0.785에서 0.946으로 오름. 런지 정확도: 왼발이 앞일 때 0.00에서 0.93, 오른발이 앞일 때 0.74에서 0.98 ([그림](results/figures/fig_lunge_side.png)).
- 남은 오류는 squat와 lunge 사이에서만 생김 ([혼동 행렬](results/figures/exp3_cnn_test_confusion.png)). 학습에 쓰지 않은 대각선 촬영 스쿼트 (squat_05)에서 일어서는 구간을 lunge로 예측함 (22개 중 3개). 정의하지 않은 동작 (사이드 런지)은 squat/lunge로 단정함. 원인과 해결 방안은 [실패 분석](docs/03_failure_and_demo.md)에 있음.
- 재현성: `run_all.py`를 다시 실행하면 best checkpoint와 test 결과가 같은 값으로 나옴 (마지막 epoch의 val 수치만 CPU 비결정성 때문에 조금 다를 수 있음).

## 레포 구성
```
requirements.txt  environment.yml
scripts/   p1 (키포인트 추출) · p2 (데이터셋) · p3 (학습, MLP/CNN) · p5 (테스트 평가) · p4 (예측 영상)
           p6 (데모 영상 조립) · p7 (보고서 그래프) · run_all.py · analyze_lunge_side.py
data/      sources.csv (영상 출처, 사용 구간, 제외 이유) · keypoints_summary.csv
           raw_keypoints/<class>/ (학습·검증 15개) · test_keypoints/ (직접 촬영 3개)
           spare_keypoints/ (학습에 쓰지 않은 YouTube 7개) · extra_keypoints/ (사이드 런지)
checkpoints/  실험별 seed별 모델 (.pth) · <exp>_config.json
results/   runs.csv · test_runs.csv · *_history.csv · *_test_windows.csv · figures/
docs/      문제·라벨 정의 · 실험 기록 · 실패 분석
```
키포인트 `.npz`는 `data` (N, 6) = [frame, landmark, x, y, z, visibility], `fps`, `source` (YouTube 링크 또는 상대 경로)로 구성됨.

### 레포에 올리지 않은 것
- **영상 전부** (`data/raw_videos`, `data/test_videos`, `data/demo`, `*.mp4`): 직접 촬영한 영상은 얼굴이 나오는 개인정보이고, YouTube 영상은 재배포 권리가 없음. 대신 키포인트만 올렸고, YouTube 원본은 `data/sources.csv`에 링크와 사용 구간으로 남김.
- 스크립트로 다시 만들 수 있는 파일 (`data/dataset/`), `__pycache__/`, `.vscode/` (`.gitignore`로 제외).
- 체크포인트는 개당 약 1.5 MB 이하라 그대로 포함함.
