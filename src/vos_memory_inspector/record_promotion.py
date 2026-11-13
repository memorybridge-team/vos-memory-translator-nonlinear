"""Keep the source model's latest visible record as a conditioning record after the switch.

SAM 2 keeps two kinds of memory: prompted (conditioning) frames, which stay for the whole video and are
attended without a temporal offset, and a FIFO queue of the N=6 latest unprompted frames (Ravi et al.,
ICLR 2025, p.5, "Memory bank"; ``sam2_base._prepare_memory_conditioned_features`` gives every conditioning
frame ``t_pos = 0``). A translated recent record therefore leaves Base+'s memory within six frames of the
switch, and from then on only the conditioning record (the prompt frame) still carries anything from the
source model. This transform turns the latest recent record in which the source saw the object
(presence logit > 0) into a conditioning record, so the source's last view of the object stays in
memory, as the prompt does.

Sources:

- SAM 2 (Ravi et al. 2025, p.5): conditioning frames and the recent FIFO; frames given a prompt become
  conditioning frames. Follows from the model: no new mechanism, only which records are marked.
- DAM4SAM (Videnovic, Lukezic & Kristan, CVPR 2025, Sec. 3.2) and the hybrid memory of Alansari et al.
  (arXiv 2512.22624, p.3-4): beside the recent-appearance memory, a SAM2 tracker keeps a few selected
  past frames ("anchor frames") long-term without temporal encoding. Close analogy: they select anchors
  by a distractor test during tracking; here one record is chosen once, at the switch, by visibility.
- OLV (orig_lastvis), the baseline of this project: Base+ re-encodes the prompt and the source's last
  visible mask as prompts from past RGB. This transform is its RGB-free counterpart on translated records.

Not shown by any source: that a *translated* record (with its translation error) helps more than it
hurts once it is kept for the rest of the video. That is the open question an evaluation must answer.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from .state_schema import CanonicalState


def promote_latest_visible_record(state: CanonicalState, *, threshold: float = 0.0
                                  ) -> tuple[CanonicalState, list[list[int | None]]]:
    """Mark, per object, the latest valid non-conditioning record with presence logit > ``threshold``
    as conditioning. Returns the new state and the promoted frame index per [batch][object]
    (``None`` when no record qualifies; the object is then left unchanged)."""

    state.validate()
    cond = state.is_conditioning.clone()
    promoted: list[list[int | None]] = []
    batch, objects, records = cond.shape
    for b in range(batch):
        row: list[int | None] = []
        for o in range(objects):
            best, best_frame = None, None
            for k in range(records):
                if not bool(state.validity[b, o, k]) or bool(cond[b, o, k]):
                    continue
                if float(state.presence_logits[b, o, k].max()) <= threshold:
                    continue
                frame = int(state.frame_indices[b, o, k])
                if best_frame is None or frame > best_frame:
                    best, best_frame = k, frame
            if best is not None:
                cond[b, o, best] = True
            row.append(best_frame)
        promoted.append(row)
    metadata = dict(state.metadata) if isinstance(state.metadata, dict) else {}
    metadata["promoted_to_conditioning"] = promoted
    return replace(state, is_conditioning=cond, metadata=metadata).validate(), promoted


def promoted_frames(state: CanonicalState) -> torch.Tensor:
    """Frame indices that are conditioning in ``state`` (for checks)."""

    return state.frame_indices[state.is_conditioning & state.validity]
