# Structure study (2026-11-13), Small -> Base+

Server copies of the scripts used for the mask-path study. They run on gpu-server inside
`/workspace/translator-structure-20261113/` next to the design-review evaluator (`jf_eval.py`,
`unseen_eval.py`) and the end-to-end trainer (`train_e2e_stitched.py`), which are not in this repository.

- `fit_gains.py`: per-channel output std of a translator against the target (moment-matching check).
- `struct_eval.py`: J&F evaluator with oracle sources (`reenc`: Base+ re-encodes Small's own masks; needs past
  RGB, upper bound only) and `model:<key>` for translators that take Small's masks.
- `gen_mask_data.py`: training cases with Small's records, stored masks and the `reenc` targets.
- `train_e2e_mask.py`: end-to-end fine-tuning toward Base+ reading Small's track; `--arm mask` uses
  `models/mask_conditioned.py`, `--arm plain` is the control without the mask path.
- `main_pipeline.sh`: the order the runs were made in.
