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
