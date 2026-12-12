# 실험 기록

공통 조건: 학습 데이터는 YouTube 영상 15개 (클래스당 5개). 영상 단위로 train/val을 나눔 (클래스당 train 4개, val 1개, split seed 42).
- val 영상: jumping_jack_10, lunge_05, squat_06
- 윈도우: 30 프레임, stride 15, 입력 shape (N, 30, 99) = 30 프레임 × 33 관절 × (x, y, z)
- 윈도우 수: train 432 (jj 114 / lunge 108 / squat 210), val 122 (jj 63 / lunge 14 / squat 45)
- 학습 seed는 0, 1, 2로 3번 반복하고 mean ± std로 보고함

## Exp 0. Baseline (제공된 MLP 그대로)

- 모델: Flatten(2970) → Linear 128 → ReLU → Linear 64 → ReLU → Linear 3
- Adam lr 1e-3, batch 16, 30 epoch, CrossEntropy, 전처리 없음
- 원본 코드에서 바꾼 것: 클래스 수를 2에서 `len(labels)` = 3으로, seed를 인자로 받게 함, 학습 기록을 저장함

| seed | best val acc (epoch) | 마지막 epoch train acc | 마지막 epoch val acc |
|---|---|---|---|
| 0 | 0.779 (2) | 0.981 | 0.484 |
| 1 | 0.762 (4) | 0.995 | 0.590 |
| 2 | 0.730 (5) | 1.000 | 0.533 |
| **mean ± std** | **0.757 ± 0.025** | 0.992 | 0.536 ± 0.053 |

Val confusion matrix (seed 0, best checkpoint, 행 = 정답):

| 정답 \ 예측 | jumping_jack | lunge | squat |
|---|---|---|---|
| jumping_jack (63) | 48 | 6 | 9 |
| lunge (14) | 0 | **2** | **12** |
| squat (45) | 0 | 0 | 45 |

**진단**
1. 과적합: train acc는 약 1.0까지 오르지만 val loss는 epoch 2~5 이후 계속 증가함 (0.9에서 3~5로). best epoch가 아주 이름.
2. 런지에서 스쿼트로의 오분류: 3개 seed 모두에서 런지 윈도우 14개 중 10~12개를 squat로 예측함. 두 동작은 무릎을 굽히는 패턴이 비슷하고, 런지 학습 데이터가 짧음 (lunge 71 s vs squat 125 s).
3. 원시 좌표를 그대로 사용: 사람의 키, 카메라 거리, 몸 방향에 따라 좌표값 자체가 달라짐. 영상마다 fps도 24~60으로 다름 (30 프레임 윈도우가 나타내는 시간이 0.5~1.25초로 달라짐).

**다음 실험 후보**: fps를 30으로 통일하고 빠진 프레임을 보간 → 골반 중심, 몸 크기 정규화 → 시간 구조를 쓰는 모델 (1D-CNN/GRU) → 클래스 불균형 보정

### Exp 0 테스트 결과 (직접 촬영한 영상, 학습에 사용하지 않음)

테스트 데이터: 직접 촬영 / 집 / 정면 / 클래스당 1개 (squat 37.6 s, lunge 37.7 s, jumping_jack 25.3 s). 휴대폰 영상에 180° 회전 메타데이터가 있어서 p1에서 프레임을 회전한 뒤 추출함. 포즈 검출률은 3개 영상 모두 100%.

| seed | 윈도우 정확도 | 영상 단위 정확도 (softmax 평균) |
|---|---|---|
| 0 | 0.792 | 2/3 (lunge를 jumping_jack으로 예측) |
| 1 | 0.772 | 2/3 (lunge를 jumping_jack으로 예측) |
| 2 | 0.792 | 3/3 |
| **mean ± std** | **0.785 ± 0.012** | |

혼동 행렬은 `results/figures/exp0_baseline_test_confusion.png`에 있음 (3개 seed 합). squat 100%, jumping_jack 99%, **lunge 43%** (jumping_jack 33%, squat 24%).

**실패 분석: 앞에 내민 다리 방향**

테스트 런지 영상은 좌우 다리를 번갈아 내밀어서 약 9초 주기로 예측이 바뀜. 윈도우마다 앞에 있는 발을 발목 z 좌표(27 왼발목, 28 오른발목)로 판정해서 seed 0 예측과 비교함.

| 테스트 런지 윈도우 | lunge | squat | jumping_jack |
|---|---|---|---|
| 오른발이 앞 (43) | **33** | 9 | 1 |
| 왼발이 앞 (28) | **0** | 4 | 24 |

학습용 런지 영상에서 오른발이 앞인 프레임 비율: lunge_01 100%, lunge_03 78%, lunge_10 26% (왼발 65%), lunge_02 39% / 49%. val로 빠진 lunge_05는 89%가 오른발 앞. 즉 학습 데이터가 "오른발이 앞인 런지"에 치우쳐 있어서, 모델은 런지를 "왼발과 오른발이 대칭이 아닌 동작"이 아니라 "오른쪽으로 비대칭인 동작"으로 학습함.

**다음 실험 (Exp 1 후보)**: 좌우 반전 데이터 증강. x 좌표의 부호를 바꾸고 왼쪽/오른쪽 관절 번호를 서로 바꾼 사본을 train에 추가함. 런지의 앞다리 방향 편향을 없애는 것이 목표.

## Exp 1. 좌우 반전 데이터 증강

- **진단 (Exp 0)**: 테스트 런지에서 왼발이 앞인 윈도우를 0% 맞힘. 학습용 런지가 대부분 오른발이 앞이라서 모델이 다리 방향까지 외움.
- **바꾼 것**: `p2_create_dataset.py --mirror`. train 윈도우마다 좌우 반전 사본을 추가함 (x 부호 반전과 왼쪽/오른쪽 관절 16쌍 교환). train 432개에서 864개로 늘어남. val과 test는 그대로. 모델과 하이퍼파라미터는 Exp 0과 같음.
- 재현: `python scripts/p2_create_dataset.py --mirror` → `python scripts/p3_train_mlp.py --exp exp1_mirror --seed {0,1,2}` → `python scripts/p5_evaluate.py --exp exp1_mirror`

| | val acc (best) | test 윈도우 acc | test 영상 acc |
|---|---|---|---|
| Exp 0 baseline | 0.757 ± 0.025 | 0.785 ± 0.012 | 0.78 (7/9) |
| **Exp 1 mirror** | **0.913 ± 0.019** | **0.914 ± 0.097** | **1.00 (9/9)** |

seed별 test 윈도우 acc: 0.959 / 0.802 / 0.980

테스트 런지를 앞다리 방향별로 나눈 정확도 (`python scripts/analyze_lunge_side.py`, mean ± std, 3개 seed):

| | 오른발이 앞 (43) | 왼발이 앞 (28) |
|---|---|---|
| Exp 0 | 0.74 ± 0.04 | **0.00 ± 0.00** |
| Exp 1 | 0.84 ± 0.28 | **0.85 ± 0.23** |

테스트 혼동 행렬 (3개 seed 합, `results/figures/exp1_mirror_test_confusion.png`): lunge 정답 185/222 (83%, Exp 0은 43%), lunge를 jumping_jack으로 31개, squat를 lunge로 14개.

**해석**
- 왼발이 앞인 런지가 0%에서 85%로 오름. 데이터 편향이 실패 원인이었다는 진단이 맞았음.
- val acc도 0.76에서 0.91로 오르고 best epoch가 늦어짐 (3.7에서 6.3). 같은 모델이라도 데이터를 늘리니 과적합이 줄어듦.
- **남은 문제**: seed에 따라 편차가 큼. seed 1은 런지를 51~57%만 맞혀서 test std가 0.097. val의 런지가 영상 1개(윈도우 14개)뿐이라 best checkpoint 선택이 불안정함. 또한 MLP는 30 프레임을 그냥 이어 붙인(Flatten) 2970차원 벡터로 보기 때문에 "시간에 따른 움직임"을 직접 다루지 못함.
