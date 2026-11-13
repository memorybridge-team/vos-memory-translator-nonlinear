#!/usr/bin/env python3
"""End-to-end fine-tuning toward Base+ reading *Small's track* (2026-11-13 structure study).

Same loss, schedule and scenarios as train_e2e_stitched.py (frozen Base+ memory attention and mask decoder; the
student's memory-conditioned feature, mask and object score are pulled toward the teacher's). What changes:
  teacher records  y_rm = Base+'s memory encoder on Small's own masks (gen_mask_data.py), not Base+'s own track
  pointers         Small's pointers through the frozen pointer head, for teacher and student alike
  --arm mask       MaskConditionedTransformerTranslator: Small's stored mask through Base+'s frozen mask
                   downsampler + a zero-start 1x1 (starts equal to --init)
  --arm plain      the Transformer translator itself, same data and loss (control: the target change alone)
"""
import argparse, hashlib, json, math, os, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from train_e2e_stitched import Teacher, compare, CHECKPOINT, OFFSETS, TRAIN_OFFSETS, RECENT_READ, MEAN, STD
from jf_eval import SCALES, video_paths
from vos_memory_inspector.translator_artifact import load_learned_translator
from vos_memory_inspector.models.mask_conditioned import MaskConditionedTransformerTranslator


class Store:
    def __init__(self, folder):
        self.files = sorted(Path(folder).glob('[0-9]*.pt'))
        self.videos = {}

    def split(self, held):
        order = sorted(self.files, key=lambda f: hashlib.sha256(f.name.encode()).hexdigest())
        return order[held:], order[:held]

    def item(self, path, offset):
        d = torch.load(path, map_location='cpu', weights_only=False)
        c = d['case']
        key = c['video_id']
        if key not in self.videos:
            self.videos[key] = video_paths(c['dataset'], key)[0]
        paths = self.videos[key]
        switch = d['switch']
        offset = min(offset, len(paths) - 1 - switch)
        if offset < 1:
            return None
        from sam2.utils.misc import _load_img_as_tensor
        image, _, _ = _load_img_as_tensor(str(paths[switch + offset]), 1024)
        return dict(x=d['x'], y=d['y_rm'], p=d['p'], mask=d['mask'], frames=d['frames'].numpy(), cond=d['cond'].numpy().astype(bool),
                    switch=switch, count=len(paths), image=(image.float() - MEAN) / STD, offset=offset)


class Feed:
    def __init__(self, store, files, seed, workers=4, depth=12):
        self.store, self.files, self.pool = store, files, ThreadPoolExecutor(workers)
        self.rng = np.random.default_rng(seed)
        self.pending = deque(self.pool.submit(store.item, *self.draw()) for _ in range(depth))

    def draw(self):
        return self.files[int(self.rng.integers(len(self.files)))], int(self.rng.choice(TRAIN_OFFSETS))

    def next(self):
        while True:
            job = self.pending.popleft()
            self.pending.append(self.pool.submit(self.store.item, *self.draw()))
            item = job.result()
            if item is not None:
                return item


def used(item):
    return item['cond'] | (item['frames'] >= item['switch'] - RECENT_READ)


def one(teacher, model, arm, item, scenario, device):
    x = item['x'].to(device).float()
    y = item['y'].to(device)
    with torch.no_grad():
        q = model.pointer(item['p'].to(device))
    view = teacher.image(item['image'])
    alone = scenario == 'alone'
    with torch.no_grad():
        target = teacher.read(view, item, y, q, alone)
    keep = torch.from_numpy(used(item) if scenario == 'all' else item['cond']).to(device)
    if arm == 'mask':
        h = model.spatial_with_masks(x[keep], item['mask'].to(device).float()[keep])
    else:
        h = model.spatial(x[keep])
    spatial = y.clone()
    spatial[keep] = h.to(torch.bfloat16)
    student = teacher.read(view, item, spatial, q, alone)
    terms, info = compare(student, target)
    terms['state'] = (h - y[keep].float()).square().mean() / SCALES['spatial'] ** 2
    return terms, info


@torch.no_grad()
def measure(teacher, model, arm, items, device):
    row = {}
    for scenario in ('cond', 'alone', 'all'):
        sums = dict(bad=0)
        for item in items:
            terms, info = one(teacher, model, arm, item, scenario, device)
            for k, v in {**terms, **info}.items():
                sums[k] = sums.get(k, 0.) + float(v)
            sums['bad'] += info['iou'] < .5
        row[scenario] = {k: round(v / len(items), 5) for k, v in sums.items()}
    return row


def build(args, device):
    base = load_learned_translator(Path(args.init), 'transformer').to(device).float()
    if args.arm == 'plain':
        return base
    raw = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    raw = raw.get('model', raw)
    state = {k: v for k, v in raw.items() if k.startswith('memory_encoder.mask_downsampler.')}
    return MaskConditionedTransformerTranslator.from_transformer(base, state, source=Path(CHECKPOINT).name).to(device).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--init', required=True)
    ap.add_argument('--arm', choices=('mask', 'plain'), required=True)
    ap.add_argument('--updates', type=int, default=8000)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--cond-share', type=float, default=.7)
    ap.add_argument('--w-feature', type=float, default=10.)
    ap.add_argument('--w-mask', type=float, default=5.)
    ap.add_argument('--w-score', type=float, default=.5)
    ap.add_argument('--lam', type=float, default=.1)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--held-out', type=int, default=64)
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--val-every', type=int, default=2000)
    ap.add_argument('--check-start', action='store_true', help='print the held-out measures of the start model and exit')
    args = ap.parse_args()
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('E2E_GPU_FRACTION', .9)))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / 'result.json').exists():
        print('exists', out); return
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed + 1)
    teacher = Teacher(device)
    model = build(args, device)
    model.pointer.requires_grad_(False)
    store = Store(args.data)
    fit, held = store.split(args.held_out)
    with ThreadPoolExecutor(6) as pool:
        items = [i for i in pool.map(lambda kv: store.item(kv[1], OFFSETS[kv[0] % len(OFFSETS)]), enumerate(held)) if i is not None]
    if args.check_start:
        model.eval(); print(json.dumps(measure(teacher, model, args.arm, items, device))); return
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    print(len(fit), 'fit cases', len(items), 'held-out items', sum(p.numel() for p in params), 'trainable', flush=True)
    history = []

    def validate(step):
        model.eval(); row = dict(step=step, dev=measure(teacher, model, args.arm, items, device)); model.train()
        history.append(row); print(json.dumps(row), flush=True)

    validate(0)
    feed = Feed(store, fit, args.seed)
    started, sums = time.monotonic(), {}
    for step in range(args.updates):
        lr = args.lr * min(1, (step + 1) / 200) * .5 * (1 + math.cos(math.pi * step / args.updates))
        for g in opt.param_groups:
            g['lr'] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(args.batch):
            item = feed.next()
            scenario = 'cond' if rng.random() < args.cond_share else 'all'
            terms, info = one(teacher, model, args.arm, item, scenario, device)
            loss = args.w_feature * terms['feature'] + args.w_mask * terms['mask'] + args.w_score * terms['score'] + args.lam * terms['state']
            (loss / args.batch).backward()
            for k, v in {**terms, **info}.items():
                sums[k] = sums.get(k, 0.) + float(v)
        torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        done = step + 1
        if done % args.log_every == 0:
            n = args.log_every * args.batch
            print(json.dumps(dict(step=done, lr=round(lr, 7), seconds=round(time.monotonic() - started, 1), **{k: round(v / n, 5) for k, v in sums.items()})), flush=True)
            sums = {}
        if done % args.val_every == 0 or done == args.updates:
            validate(done)
    payload = model.to_payload()
    torch.save({model.name: payload, 'e2e_finetune': dict(args=vars(args), init=args.init)}, out / 'paired_translators.pt')
    (out / 'result.json').write_text(json.dumps(dict(args=vars(args), history=history, seconds=time.monotonic() - started), indent=1))
    print(out, 'finished', flush=True)


if __name__ == '__main__':
    main()
