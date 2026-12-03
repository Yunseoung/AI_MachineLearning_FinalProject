# Assignment 3 – 3D Motion Data Post-Processing

pip list
torch == 2.8.0
torchvision == 0.23.0
mediapipe == 0.10.21
opencv-python == 4.11.0.86
pandas == 2.3.3
pytubefix == 11.3.0
viser == 1.1.1

python version - 3.9.25

인공지능과 머신러닝 01분반 · Assignment 3

YouTube 런지(Lunge) 영상 1개에서 MediaPipe BlazePose로 3D 모션을 추출하고, 데이터의 문제점을 찾은 뒤
**제공된 후처리 방법**과 **보너스 후처리(스무딩)** 를 적용해 처리 전후를 비교합니다.

| 단계 | 과제 항목 | 코드 |
|---|---|---|
| 1 | Data Acquisition | `scripts/p1_create_raw_keypoints.py` |
| 2 | Problem Identification | `scripts/p1_1_identify_problems.py` |
| 3 | Post-processing (제공 + 보너스) | `scripts/p1_2_post_processing.py` |
| 4 | Results & Analysis | `scripts/p1_3_compare_results.py` |

---

## 1. Environment

```bash
conda create -n motion python=3.10 -y
conda activate motion
conda install -c conda-forge ffmpeg -y
pip install "numpy<2" scipy pandas pillow matplotlib pyyaml networkx mediapipe==0.10.21 tensorflow==2.15.0 opencv-python==4.11.0.86 pytubefix==11.3.0 tqdm==4.67.1 protobuf==4.25.3 imageio imageio-ffmpeg rich websockets yourdfpy viser
```

- `numpy<2` : mediapipe 0.10.21 / tensorflow 2.15 는 numpy 2.x 와 호환되지 않음
- `pytubefix==11.3.0` : 10.2.1 은 YouTube BotDetection 으로 다운로드가 막힘

## 2. Run

`final_project/` 폴더 안에서 순서대로 실행합니다.

```bash
python scripts/p1_create_raw_keypoints.py   # 1) 영상 다운로드 + 3D 키포인트 추출
python scripts/p1_1_identify_problems.py    # 2) 문제점 지표 · 그래프 + 원본 3D 재생
python scripts/p1_2_post_processing.py      # 3) 제공 방법 + 보너스 후처리, 3D 비교 재생
python scripts/p1_3_compare_results.py      # 4) Raw / Provided / Enhanced 비교
```

- 3D 뷰어(viser)는 터미널에 출력된 주소(보통 `http://localhost:8080`)를 브라우저로 열어 확인하고, `Ctrl + C` 로 종료합니다.
- `p1_1_identify_problems.py --no-vis` : 3D 뷰어 없이 지표 · 그래프만 생성

### Outputs
| 경로 | 내용 |
|---|---|
| `data/raw_keypoints/*.npz` | 추출된 원본 3D 키포인트 (`[frame, landmark, x, y, z, visibility]`) |
| `data/processed/*_raw.npy` · `_target.npy` · `_enhanced.npy` | 원본 · 제공 방법 · 보너스 결과 `(T, 33, 3)` |
| `data/figures/raw_problems.png` | 원본 데이터 문제점 그래프 |
| `data/figures/compare.png` · `compare_metrics.png` · `compare_metrics.csv` | 처리 전후 비교 |

---

## 3. Post-processing

### Provided – `create_height_corrected_target()` (수정 없음)
1. 매 프레임 양쪽 발끝(31, 32번 관절) 중 낮은 쪽 y 를 바닥으로 보고 전체 y 에서 뺌 → 발끝 = 0
2. y < 0 인 관절은 0 으로 clamp

### Bonus – `create_enhanced_target()` (추가)
| Step | 함수 | 방법 | 해결하는 문제 |
|---|---|---|---|
| a | `remove_spikes` | 관절 속도가 median + 6·MAD 를 넘어 튀었다 돌아온 값을 선형 보간 | 순간 튐 |
| b | `lowpass_filter` | Butterworth 4차 6 Hz 저역통과, `filtfilt`(양방향 → 시간 지연 없음) | 떨림 |
| c | `ground_align` | 발 관절 6개(27~32) 최저점을 바닥으로, 바닥 오프셋도 3 Hz 로 스무딩 | 바닥 |

제공 방법은 매 프레임 흔들리는 발끝에 맞춰 몸 전체를 옮기기 때문에 발의 떨림이 온몸으로 퍼집니다.
`ground_align` 은 바닥 높이 자체를 부드럽게 맞춰 이 문제를 해결합니다.

## 4. Results (lunge, 327 frames)

| Metric (lower = better) | Raw | Provided | Enhanced |
|---|---|---|---|
| Jitter – 평균 가속도 (m/s²) | 30.18 | 31.76 (+5 %) | **10.26 (−66 %)** |
| Below floor – y < 0 관절 (%) | 27.56 | **0** | **0** |
| Floor std – 바닥 높이 흔들림 (cm) | 12.82 | **0** | 0.25 |
| Bone CV – 팔·다리 뼈 길이 변동 (%) | 13.49 | 13.51 | 13.84 |

- 제공 방법은 바닥 문제를 해결하지만 떨림은 오히려 약간 증가
- 보너스 방법은 바닥 문제를 해결하면서 떨림을 66 % 감소
- 한계: 스무딩은 뼈 길이 변동을 줄이지 못함 → bone-length constraint 로 개선 가능

![compare](data/figures/compare.png)

---

## 5. 원본 코드 대비 변경 사항

| 파일 | 상태 | 내용 |
|---|---|---|
| `scripts/p1_create_raw_keypoints.py` | 원본 | 영상 URL 만 런지 영상으로 지정 |
| `scripts/p1_1_identify_problems.py` | **신규** | 문제점 지표 출력, 그래프, 원본 3D 재생 |
| `scripts/p1_2_post_processing.py` | **수정** | 보너스 함수 4개 추가 · Unity CSV 저장 주석 처리(Unity 미사용) · 존재하지 않는 예시 파일 경로 오류 수정(제공 vs 보너스 나란히 재생) |
| `scripts/p1_3_compare_results.py` | **신규** | 세 방법 지표 비교, 그래프 · CSV |
| `environment.yml` | 원본 | 실제 사용 버전은 위 *Environment* 참고 (pytubefix 11.3.0) |

`p2_create_dataset.py`, `p3_train_mlp.py`, `p4_predict.py` 는 기말 프로젝트용 원본 코드입니다.
영상(`data/raw_videos/`)과 처리 결과(`data/processed/`)는 용량 · 저작권 문제로 저장소에 포함하지 않으며, 위 실행 순서로 다시 생성할 수 있습니다.
