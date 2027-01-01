# 최소 handoff API 검증 (2026-09-21)

CPU / PyTorch 2.13.0 / seed 7 / 고정 SAM2 SHA와 checkpoint SHA256은 각 JSON에 기록.
합성 64×64 이미지 3장을 공식 1024 입력 preprocessing으로 추론했다.

| 실행 | 결과 |
|---|---|
| Base+→Base+, Identity, forward | native logit 최대 오차 0, mask 일치율 1.0 |
| Base+→Base+, Identity, reverse | native logit 최대 오차 0, mask 일치율 1.0 |
| Small→Base+, Identity, forward | target frame 2 추론 성공, 과거 backbone 호출 없음 |
| Small→Base+, 예시 미학습 MLP, reverse | target frame 0 추론 성공 |
| unittest 5개 | wire 필드/거부 규칙, MLP gradient, 실제 SAM2 제어 흐름, 다중 객체, 방향, 재개, 실패시 원본 보존 통과 |

## DAVIS 실제 영상 Base+→Base+ 검사

`motocross-jump` 40프레임의 객체 1·2를 첫 GT mask로 등록하고 frame 20에서
Identity API로 전환했다. frame 21–39 전체를 native continuation과 비교했다.

| 검사 | 결과 |
|---|---|
| Wire의 maskmem_features/obj_ptr | 전 record bitwise 일치 |
| 전환 시 42개 객체별 history record | memory/pointer/target 재생성 PE bitwise 일치 |
| 객체 등록부·frame kind·frames_tracked | 일치 |
| 후속 19프레임 output logits | 전 프레임 bitwise 일치, 최대 절대 오차 0 |
| 후속 binary masks | 전 픽셀 일치, agreement 1.0 |
| 새로 생성된 38개 객체별 record | memory/PE/pointer/mask/score 모두 bitwise 일치 |
| source 전체 inference_state | 불일치(설계대로 prompt, 과거 pred_masks/score, cache/runtime 필드 미전송) |

따라서 고정 모델·방향에서 **continuation에 필요한 상태와 결과는 이 사례에서 100% 유지**됐다.
반면 source inference_state 전체를 복제하는 API는 아니다. 상세 수치와 provenance는
`davis_motocross_jump_base_roundtrip.json`에 있다. 실행은 다음과 같다.

```bash
PYTHONPATH=src ../sam2/.venv/bin/python scripts/evaluate_davis_api_roundtrip.py \
  --sam2-repo ../sam2 \
  --checkpoint ../sam2/checkpoints/sam2.1_hiera_base_plus.pt \
  --davis-root ../test_benchmark/data/public_video_candidates/davis2017_official_10/DAVIS \
  --sequence motocross-jump --switch-frame 20 --device cpu \
  --output reports/api/davis_motocross_jump_base_roundtrip.json
```

neural checkpoint smoke와 unittest의 neural test double 범위를 구별한다.
위 합성 checkpoint 검사는 단일 객체·짧은 영상이며 데이터셋 정확도/학습 성공을 뜻하지 않는다.
역방향 frame 0 비교는 native/source와 injected/target 모두 같은 경계 adapter를 사용한다.
Base+ forward와 Small reverse JSON은 backbone 계측을 추가하기 전 실행이다.

## DAVIS Small→Base+ Identity baseline

같은 `motocross-jump`의 frame 20에서 Small의 42개 history record를 보내고,
학습된 translator 가중치 없이 Identity로 Base+가 frame 21–39를 이어가게 했다.

| 방법 | J | F | J&F |
|---|---:|---:|---:|
| Small native continuation | 0.9070 | 0.9114 | 0.9092 |
| Small→Base+ Identity handoff | 0.0181 | 0.0085 | 0.0133 |
| Base+ native full replay | 0.9212 | 0.9466 | 0.9339 |

API 수신과 19프레임 continuation은 완료됐고 wire tensor는 bitwise 유지됐지만,
전환 후 출력은 Small native와 비교해 binary pixel agreement 0.8982, J&F 0.0133으로
붕괴했다. pixel agreement는 배경 pixel이 많아 높게 보이므로 J/F와 함께 판독해야 한다.
따라서 두 모델의 tensor shape이 같다는 것만으로는 의미를 보존하지 못하며,
Small→Base+에는 학습된 nonlinear translator가 필요하다. 이 결론은 단일 영상·단일 전환점 baseline에 한한다.
세부 프레임/객체별 수치와 provenance는
`davis_motocross_jump_small_to_base_identity.json`에 있다. J/F는 공식 benchmark harness가
아닌 경량 DAVIS-style 평가다.

```bash
PYTHONPATH=src ../sam2/.venv/bin/python scripts/evaluate_davis_small_to_base.py \
  --sam2-repo ../sam2 \
  --small-checkpoint ../sam2/checkpoints/sam2.1_hiera_small.pt \
  --base-checkpoint ../sam2/checkpoints/sam2.1_hiera_base_plus.pt \
  --davis-root ../test_benchmark/data/public_video_candidates/davis2017_official_10/DAVIS \
  --sequence motocross-jump --switch-frame 20 --device cpu \
  --output reports/api/davis_motocross_jump_small_to_base_identity.json
```

재현: `PYTHONPATH=src ../sam2/.venv/bin/python scripts/smoke_handoff_api.py`
공통 인자 `--sam2-repo ../sam2 --checkpoint-dir ../sam2/checkpoints`에 다음을 조합한다.

- `--source base_plus --output reports/api/base_forward.json`
- `--source base_plus --reverse --output reports/api/base_reverse.json`
- `--source small --output reports/api/small_forward.json`
- `--source small --reverse --head example_mlp --output reports/api/small_reverse_mlp.json`

코드 변경 후 commit 전 실행하여 JSON의 code_head는 부모 커밋이며 working_tree_dirty=true이다.
이 보고서와 함께 보관한 handoff_api.py 및 smoke_handoff_api.py가 검증 대상이다.
