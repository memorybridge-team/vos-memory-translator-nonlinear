# Small → Base+ 최소 전송 API

2026-09-21 사용자 요구를 따르는 별도 API: `vos_memory_inspector.handoff_api`.
기존 CanonicalState 경로는 보존한다. 이 API는 presence/mask/prompt까지 옮기는
기존 경로와 다르게 아래 필드만 전송한다. HTTP 서버에 종속되지 않는 Python/bytes
경계이므로 함수 호출, 파일, 소켓의 같은 payload로 사용할 수 있다.

## Wire v1

`MemoryPacket`의 object_ids 순서에 records 그룹이 대응한다. 객체별 record는
SAM2VideoPredictor의 `output_dict_per_obj[idx][cond/non_cond_frame_outputs][frame_idx]`
한 항목에 해당한다. 객체마다 record 수가 달라도 되며 padding/고정 K=7을 요구하지 않는다.

| 필드 | 타입/shape | 의미 |
|---|---|---|
| object_ids | int/string 목록 | SAM2 obj_ids의 외부 객체 ID, 순서 보존 |
| current_frame_idx | int | source가 마지막으로 처리한 프레임 |
| reverse | bool | SAM2의 추론 방향: False 정방향, True 역방향 |
| records[object][record].frame_idx | int | 원본 history dictionary key |
| is_conditioning | bool | cond/non-cond 저장소 구분 |
| maskmem_features | float tensor [1,64,H,W] | 모델 출력 dtype 유지, 기본 grid 64×64 |
| obj_ptr | float tensor [1,256] | 모델 출력 dtype 유지 |

추가 envelope는 schema_version 하나다. `torch.save` bytes에는 tensor가 CPU로 복사되며
`torch.load(weights_only=True)`로 복원한다. 알 수 없는 필드/schema, 중복 객체/frame,
잘못된 shape, NaN/Inf, conditioning 없는 객체, 진행 방향상 미래 record를 거부한다.
인터넷 공개 endpoint의 인증/요청 크기 제한은 이 라이브러리 밖의 transport 책임이다.

## API 사용

```python
from torch import nn
from vos_memory_inspector.handoff_api import export_source, MemoryTranslator, receive_target
from vos_memory_inspector.sam2_state import init_sam2_inference_state_without_warmup

# source predictor: sam2.1_hiera_s.yaml + sam2.1_hiera_small.pt
# target predictor: sam2.1_hiera_b+.yaml + sam2.1_hiera_base_plus.pt
# 동일 모델 검증 시 source도 Base+로 생성한다.
request = export_source(source_state, current_frame_idx=t, reverse=False).to_bytes()

# 단독 head 연결은 신규 구조 실험용이다.
translator = MemoryTranslator(
    nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64)),
    nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 256)),
).eval()
response = translator.translate_bytes(request)
fresh = init_sam2_inference_state_without_warmup(target, video_path=video_path)
session = receive_target(target, fresh, response)
for frame_idx, object_ids, masks in session.propagate():
    pass
```

학습한 `ResidualMLPStateTranslator` checkpoint는 head를 직접 꺼는 대신
residual을 포함하는 adapter로 연결한다.

```python
from vos_memory_inspector.translators import ResidualMLPStateTranslator

payload = torch.load(artifact, map_location="cpu", weights_only=True)["residual_mlp"]
trained = ResidualMLPStateTranslator.from_payload(payload).eval()
translator = MemoryTranslator.from_state_translator(trained)
response = translator.translate_bytes(request)
```

`ResidualMLPStateTranslator` v2는 Base+→Base+ 최소 전송 실험에 맞춰
`spatial_memory`/`object_pointer`만 학습·직렬화한다. CanonicalState의
`presence_logits`는 기존 경로 호환을 위해 값을 그대로 통과시키지만 wire v1에는
넣지 않는다. 기존 translator payload v1은 spatial/pointer 가중치만 migration하고
이전 presence head는 의도적으로 무시한다.

Spatial head는 `[1,H,W,64] → [1,H,W,64]`, pointer head는 `[1,256] → [1,256]`의
`nn.Module`이다. 깊이, activation, residual, normalization은 API가 강제하지 않는다.
forward(packet)는 autograd를 유지하므로 사용자 loss로 학습할 수 있다.
bytes API는 추론용이고 gradient를 끊는다. 입력은 각 head의 parameter device/dtype으로
이동한다. Identity head는 원본 dtype/device를 보존한다. 저장된 head 가중치는 일반
state_dict로 관리하되 구조 설정과 함께 저장해야 한다. 실험마다 학습 가중치/seed/config를 기록한다.

## 재구축 책임과 SAM2 근거

근거는 공식 SAM2 commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`.
`sam2_video_predictor.py`의 init_state, _obj_id_to_idx, propagate_in_video와
`modeling/sam2_base.py`의 _prepare_memory_conditioned_features를 대조했다.

- translator의 target adapter인 receive_target이 target의 position module로
  maskmem_pos_enc를 생성하고 객체 등록부/history/frames_tracked_per_obj를 재구축한다.
- temporal positional encoding과 memory selection은 target의
  _prepare_memory_conditioned_features가 frame_idx, reverse, target 파라미터로
  매 프레임 계산한다. 고정된 index를 source에서 보내거나 미리 저장하지 않는다.
- 이 revision에는 consolidated_frame_inds와 tracking_has_started 필드가 없다.
  이를 가짜 호환 필드로 추가하지 않는다. conditioning history와 객체별 추적 기록이
  해당 실행 상태를 표현한다. 다른 SAM2 revision 지원은 별도 adapter 작업이다.
- 정방향은 t+1, 역방향은 t-1부터 시작한다. 공식 propagate가 역방향 시작 frame 0을
  건너뛰는 경우에는 adapter가 동일 _run_single_frame_inference(reverse=True)를 호출한다.
- target의 device, 영상, preprocessing은 target runtime에서 준비한다. 동일 영상임을
  호출자가 보장해야 한다. 현재 wire에는 영상 식별자가 없으므로 영상 동일성을 인증하지 않는다.

## 의도된 범위

전송한 history의 진행 방향 바깥에서 새 프레임을 계속 추론하는 API다. source prompt 수정,
과거 frame 재방문, 중간 방향 전환은 지원하지 않는다. 그런 연산에는 제외된 pred_masks와
prompt history가 필요하다. 누락 mask/presence를 임의 값으로 꾸며 만들지 않는다.
source는 prompt 임시 출력을 먼저 consolidate하고 memory encoding을 마쳐야 한다.
fresh target을 사용하고 고정 revision/eval 모델로 실행한다. Small과 Base+는 같은 memory
shape를 사용하지만 Identity로 넘겼을 때 의미가 같다는 보장은 없다.

## 검증

```bash
PYTHONPATH=src ../sam2/.venv/bin/python -m unittest discover -s tests -p test_handoff_api.py -v
PYTHONPATH=src ../sam2/.venv/bin/python scripts/smoke_handoff_api.py \
  --sam2-repo ../sam2 --checkpoint-dir ../sam2/checkpoints \
  --source base_plus --output reports/api/base_forward.json
```

`--reverse`로 역방향, `--source small`로 Small→Base+, `--head example_mlp`로
미학습 예시 MLP 연결을 검사한다. checkpoint smoke는 생성된 3-frame 영상이며
실제 데이터셋 성능 검증이 아니다. Base+→Base+ Identity는 native mask/logit 일치도도 검사한다.

실제 DAVIS 단일 영상의 전체 future continuation 검사는 다음 명령으로 실행한다.

```bash
PYTHONPATH=src ../sam2/.venv/bin/python scripts/evaluate_davis_api_roundtrip.py \
  --sam2-repo ../sam2 \
  --checkpoint ../sam2/checkpoints/sam2.1_hiera_base_plus.pt \
  --davis-root ../test_benchmark/data/public_video_candidates/davis2017_official_10/DAVIS \
  --sequence motocross-jump --switch-frame 20 --device cpu \
  --output reports/api/davis_motocross_jump_base_roundtrip.json
```

2026-09-21 실행에서 두 객체의 frame 21–39 logits와 binary mask, 새 memory record가
모두 native와 bitwise 일치했다. 이 결과는 continuation state의 동일성을 보이며,
의도적으로 전송하지 않는 prompt/과거 mask/score/cache를 포함한 전체 inference_state
dictionary의 동일성을 뜻하지 않는다.
