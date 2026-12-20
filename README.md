# 맨몸 운동 동작 분류 (Exercise Action Classification)

영상에서 MediaPipe 3D 키포인트를 뽑아 다섯 가지 맨몸 운동 동작을 분류합니다.

| 클래스 | 폴더 이름 |
|---|---|
| 사이드 스텝 | `side_step` |
| 스텝업 | `step_up` |
| 런지 | `lunge` |
| 스쿼트 | `squat` |
| 점핑잭 | `jumping_jack` |

## 1. 설치

Python 3.10

    pip install -r requirements.txt

MediaPipe 0.10.21 기준입니다. 더 최신 버전만 설치되는 환경(예: Colab)에서도 동작하며,
그 경우 첫 실행 때 포즈 모델 파일을 `checkpoints/`에 자동으로 내려받습니다.

## 2. 데이터

원본 영상은 올리지 않고 키포인트만 올립니다.

- `data/raw_keypoints/<class>/*.npz` : 학습·검증용 (영상 단위로 8:2 분할)
- `data/test_keypoints/<class>/*.npz` : 테스트용 (학습·검증에 쓰지 않은 영상)
- `data/urls.json` : 공개 영상의 출처 링크
- `results/extraction_log.json` : 영상별 프레임 수, 사람 인식 프레임 수, 출처

각 `.npz`는 (frame, landmark, x, y, z, visibility) 행으로 저장됩니다. y는 위쪽이 +입니다.

## 3. 학습 명령

레포만 받은 경우(영상 없음) p1은 건너뛰고 p1_2부터 실행합니다.

    python scripts/p1_create_raw_keypoints.py          # 영상 -> 키포인트 (영상이 있을 때만)
    python scripts/p1_2_post_processing.py --method smooth
    python scripts/p2_create_dataset.py --features angle --occlusion none
    python scripts/p3_train_mlp.py --dataset angle_none --model mlp --tag E1_angle

실험 전체를 한 번에 다시 돌리려면:

    python scripts/run_experiments.py          # E0 ~ E8, 시드 3개씩
    python scripts/p3_2_cross_validate.py      # 학습 영상 5-겹 교차검증 (모델 선택 근거)
    python scripts/p3_3_speed_robustness.py    # 테스트 영상 속도 0.5~2배 변환 실험

| 태그 | 모델 | 입력 | 창 | 가림 후처리 |
|---|---|---|---|---|
| E0_baseline | 제공된 MLP | 좌표 99개/프레임 | 30프레임 | 없음 |
| E1_angle | MLP | 관절 각도·발 위치 특징 23개/프레임 | 30 | 없음 |
| E2a_mirror | MLP | 특징 23개 | 30 | 가려진 다리를 보이는 다리로 대칭 복원 |
| E2b_smooth | MLP | 특징 23개 | 30 | 가려진 다리를 보간 + 중앙값 필터 |
| E3_lstm | LSTM | 특징 23개 | 30 | 없음 |
| E4_both | MLP | 좌표 + 특징 (122개) | 30 | 없음 |
| E5_lstm_raw | LSTM | 좌표 | 30 | 없음 |
| E7_symstats | MLP | 좌우 무관 특징의 창 통계(평균·표준편차·최소·최대, 92개), 표준화 | 60 | 없음 |
| E8_symstats_smooth | MLP | E7과 같음 | 60 | 보간 + 중앙값 필터 |

결과는 `results/`에 저장됩니다: `experiments.csv`(실험 표), `cross_validation.csv`, `speed_test.csv`,
`confusion_matrix_<tag>.png`, `report_<tag>.txt`, `curve_<tag>.png`, `test_videos_<tag>.csv`(틀린 구간).

## 4. 데모 실행

영상에 예측 라벨과 확신도를 그려 `output/`에 MP4로 저장합니다. `--true`를 주면 맞으면 초록, 틀리면 빨강으로 표시됩니다.

    python scripts/p4_predict.py --checkpoint checkpoints/best_E8_symstats_smooth.pth --video <영상.mp4> --true lunge
    python scripts/p5_make_demo.py --checkpoint checkpoints/best_E8_symstats_smooth.pth   # 테스트 영상 전체를 하나의 데모로

영상 없이 키포인트 파일로 예측만 확인하려면:

    python scripts/p4_predict.py --checkpoint checkpoints/best_E8_symstats_smooth.pth --keypoints data/test_keypoints/lunge/znEIXTGPCV0.npz

## 5. 결과 요약

| 모델 | 교차검증 (5-겹) | 테스트 (시드 3개) |
|---|---|---|
| E0 베이스라인 MLP (좌표) | 66.2% ± 10.9 | 70.4% ± 1.5 |
| E4 MLP (좌표 + 특징) | 77.1% ± 8.6 | 66.5% ± 0.4 |
| E7 최종 (좌우 무관 특징의 60프레임 통계) | 88.4% ± 11.6 | 90.7% ± 1.2 |
| E8 (E7 + 가림 후처리) | 86.6% ± 8.9 | 87.8% ± 3.5 |

최종 모델: E7 (`checkpoints/best_E7_symstats.pth`)

![confusion matrix](results/confusion_matrix_E7_symstats.png)

## 폴더 구조

    scripts/   p1_create_raw_keypoints.py, p1_2_post_processing.py, p2_create_dataset.py,
               p3_train_mlp.py, p3_2_cross_validate.py, p3_3_speed_robustness.py,
               p4_predict.py, p5_make_demo.py, run_experiments.py
    utils/     features.py (가림 후처리, 입력 특징), pose.py (MediaPipe), viser_test.py (3D 뷰어)
    data/      raw_keypoints/, test_keypoints/, urls.json
    checkpoints/  best_<tag>.pth
    results/
