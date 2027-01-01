"""Run with unittest; uses pinned SAM2 control flow, no trained weights."""
import io
import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch
from torch import nn
try:
    from sam2.sam2_video_predictor import SAM2VideoPredictor
except ImportError as exc:
    raise unittest.SkipTest("Pinned SAM2 checkout required for API control-flow tests") from exc

from vos_memory_inspector.handoff_api import (
    KINDS, MemoryPacket, MemoryRecord, MemoryTranslator, export_source, receive_target,
)
from vos_memory_inspector.state_schema import StateSpec
from vos_memory_inspector.translators import ResidualMLPStateTranslator


def fresh():
    return dict(num_frames=6, device=torch.device("cpu"), storage_device=torch.device("cpu"),
                obj_ids=[], **{k: {} for k in (
                    "obj_id_to_idx", "obj_idx_to_id", "point_inputs_per_obj",
                    "mask_inputs_per_obj", "output_dict_per_obj", "temp_output_dict_per_obj",
                    "frames_tracked_per_obj", "constants", "cached_features")})


class Predictor:
    """Real registry/preflight/propagation, deterministic neural computation double."""
    _obj_id_to_idx = SAM2VideoPredictor._obj_id_to_idx
    _obj_idx_to_id = SAM2VideoPredictor._obj_idx_to_id
    _get_obj_num = SAM2VideoPredictor._get_obj_num
    propagate_in_video_preflight = SAM2VideoPredictor.propagate_in_video_preflight
    propagate_in_video = SAM2VideoPredictor.propagate_in_video
    image_size = 32
    backbone_stride = 16
    clear_non_cond_mem_around_input = False

    def __init__(self):
        self.calls = []
        self.memory_encoder = SimpleNamespace(position_encoding=lambda x: torch.zeros_like(x))

    def _run_single_frame_inference(self, **kw):
        self.calls.append((kw["frame_idx"], kw["reverse"]))
        mask = torch.ones(1, 1, 2, 2)
        return {"pred_masks": mask}, mask

    def _get_orig_video_res_output(self, state, masks):
        return masks, masks


def packet(reverse=False, current=2):
    frame = 5 if reverse else 0
    records = tuple((MemoryRecord(frame, True, torch.randn(1, 64, 2, 2),
                                  torch.randn(1, 256)),) for _ in range(2))
    return MemoryPacket(("car", 7), records, current, reverse)


class HandoffTests(unittest.TestCase):
    def test_wire_exact_fields_and_identity(self):
        p = packet()
        wire = p.to_bytes()
        payload = torch.load(io.BytesIO(wire), weights_only=True)
        self.assertEqual(set(payload), {"schema_version", "object_ids", "records",
                                       "current_frame_idx", "reverse"})
        self.assertEqual(set(payload["records"][0][0]), {
            "frame_idx", "is_conditioning", "maskmem_features", "obj_ptr"})
        result = MemoryPacket.from_bytes(MemoryTranslator(nn.Identity(), nn.Identity()).translate_bytes(wire))
        self.assertTrue(torch.equal(result.records[0][0].obj_ptr, p.records[0][0].obj_ptr))
        payload["maskmem_pos_enc"] = []
        stream = io.BytesIO()
        torch.save(payload, stream)
        with self.assertRaises(ValueError):
            MemoryPacket.from_bytes(stream.getvalue())

    def test_mlp_gradients_and_metadata(self):
        p = packet()
        model = MemoryTranslator(nn.Sequential(nn.Linear(64, 9), nn.GELU(), nn.Linear(9, 64)),
                                 nn.Sequential(nn.Linear(256, 11), nn.GELU(), nn.Linear(11, 256)))
        out = model(p)
        loss = sum(r.maskmem_features.square().mean() + r.obj_ptr.square().mean()
                   for group in out.records for r in group)
        loss.backward()
        self.assertTrue(all(x.grad is not None for x in model.parameters()))
        self.assertEqual(out.object_ids, p.object_ids)
        self.assertEqual(out.current_frame_idx, p.current_frame_idx)
        self.assertEqual(out.records[0][0].frame_idx, p.records[0][0].frame_idx)

    def test_residual_state_translator_adapter_preserves_full_head_semantics(self):
        torch.manual_seed(4)
        state_translator = ResidualMLPStateTranslator(
            StateSpec(64, 2, 2, 256), StateSpec(64, 2, 2, 256), hidden_dim=9
        )
        p = packet()
        adapted = MemoryTranslator.from_state_translator(state_translator)(p)
        source_record = p.records[0][0]
        expected_feature = state_translator.translate_spatial(
            source_record.maskmem_features.movedim(1, -1)
        ).movedim(-1, 1)
        expected_pointer = state_translator.translate_pointer(source_record.obj_ptr)
        self.assertTrue(torch.equal(adapted.records[0][0].maskmem_features,
                                    expected_feature))
        self.assertTrue(torch.equal(adapted.records[0][0].obj_ptr, expected_pointer))
        self.assertFalse(torch.equal(
            adapted.records[0][0].maskmem_features,
            state_translator.feature(
                source_record.maskmem_features.movedim(1, -1)
            ).movedim(-1, 1),
        ))

    def test_target_real_control_flow_and_direction(self):
        for reverse, current, expected in ((False, 2, [3, 4, 5]), (True, 3, [2, 1, 0]),
                                            (True, 1, [0]), (True, 0, []), (False, 5, [])):
            predictor = Predictor()
            state = fresh()
            session = receive_target(predictor, state, packet(reverse, current).to_bytes())
            self.assertEqual(state["obj_ids"], [])
            self.assertEqual([x[0] for x in session.propagate()], expected)
            self.assertEqual(predictor.calls, [(f, reverse) for f in expected for _ in range(2)])
            history = session.state["output_dict_per_obj"][0][KINDS[0]]
            out = next(iter(history.values()))
            self.assertTrue(torch.equal(out["maskmem_pos_enc"][0], torch.zeros(1,64,2,2)))
            self.assertNotIn("pred_masks", out)
            self.assertNotIn("object_score_logits", out)

    def test_export_and_reject_invalid_contract(self):
        predictor = Predictor()
        state = receive_target(predictor, fresh(), packet().to_bytes()).state
        exported = export_source(state, current_frame_idx=2)
        self.assertEqual(exported.object_ids, ("car", 7))
        with self.assertRaises(ValueError):
            replace(exported, current_frame_idx=-1).validate()
        with self.assertRaises(ValueError):
            replace(exported, reverse=True).validate()
        state["temp_output_dict_per_obj"][0][KINDS[0]][1] = {}
        with self.assertRaises(ValueError):
            export_source(state, current_frame_idx=2)

    def test_resume_and_failed_receive_do_not_overwrite(self):
        predictor = Predictor()
        state = fresh()
        bad_record = replace(packet().records[0][0], maskmem_features=torch.ones(1,64,3,3))
        bad = MemoryPacket((1,), ((bad_record,),), 2)
        with self.assertRaises(ValueError):
            receive_target(predictor, state, bad.to_bytes())
        self.assertEqual(state["obj_ids"], [])
        session = receive_target(predictor, state, packet().to_bytes())
        iterator = session.propagate()
        self.assertEqual(next(iterator)[0], 3)
        iterator.close()
        self.assertEqual([x[0] for x in session.propagate()], [4, 5])
        self.assertEqual(list(session.propagate()), [])


if __name__ == "__main__":
    unittest.main()
