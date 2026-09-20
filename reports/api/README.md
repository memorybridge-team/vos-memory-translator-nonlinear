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

neural checkpoint smoke와 unittest의 neural test double 범위를 구별한다.
실제 checkpoint 검사는 단일 객체·짧은 합성 영상이며 데이터셋 정확도/학습 성공을 뜻하지 않는다.
역방향 frame 0 비교는 native/source와 injected/target 모두 같은 경계 adapter를 사용한다.
Base+ forward와 Small reverse JSON은 backbone 계측을 추가하기 전 실행이다.

재현: `PYTHONPATH=src ../sam2/.venv/bin/python scripts/smoke_handoff_api.py`
공통 인자 `--sam2-repo ../sam2 --checkpoint-dir ../sam2/checkpoints`에 다음을 조합한다.

- `--source base_plus --output reports/api/base_forward.json`
- `--source base_plus --reverse --output reports/api/base_reverse.json`
- `--source small --output reports/api/small_forward.json`
- `--source small --reverse --head example_mlp --output reports/api/small_reverse_mlp.json`

코드 변경 후 commit 전 실행하여 JSON의 code_head는 부모 커밋이며 working_tree_dirty=true이다.
이 보고서와 함께 보관한 handoff_api.py 및 smoke_handoff_api.py가 검증 대상이다.
