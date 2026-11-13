#!/usr/bin/env python3
"""Fit the per-channel contrast gain of models/contrast_gain.py on fit-split records and save
``{"contrast_gain": payload}``. Closed form, no training; CPU is enough (GPU optional).

    python fit_contrast_gain.py --init <paired_translators.pt> --kind transformer \
        --data /workspace/cmmt-design-review-20261104/data/fit --records 20000 --out <dir>/paired_translators.pt

Records are drawn without replacement in a fixed order (seed 0) from the flat arrays of the design review
(src_sp.i16 / tgt_sp.i16, bf16 bits). Only fit-split data are read, so no evaluation set tunes the gain.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from vos_memory_inspector.models.contrast_gain import ContrastGainTranslator

RECORD = 64 * 64 * 64 * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--kind', default='transformer', choices=('transformer', 'residual_mlp'))
    ap.add_argument('--data', required=True)
    ap.add_argument('--records', type=int, default=20000)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    folder = Path(args.data)
    meta = torch.load(folder / 'meta.pt', map_location='cpu', weights_only=False)
    total = int(meta['count'])
    index = np.sort(np.random.default_rng(0).choice(total, min(args.records, total), replace=False))
    model = ContrastGainTranslator.from_artifact(Path(args.init), args.kind).to(args.device).float()
    fa, fb = os.open(folder / 'src_sp.i16', os.O_RDONLY), os.open(folder / 'tgt_sp.i16', os.O_RDONLY)

    def batches():
        for start in range(0, len(index), args.batch):
            rows = index[start:start + args.batch]
            x = np.empty((len(rows), 64, 64, 64), np.int16)
            y = np.empty((len(rows), 64, 64, 64), np.int16)
            for k, i in enumerate(rows):
                os.preadv(fa, [memoryview(x[k])], int(i) * RECORD)
                os.preadv(fb, [memoryview(y[k])], int(i) * RECORD)
            yield torch.from_numpy(x).view(torch.bfloat16).float(), torch.from_numpy(y).view(torch.bfloat16).float()

    gain = model.fit_gain(batches(), source=f'{folder} ({len(index)} records, seed 0)')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({model.name: model.cpu().to_payload(), 'init': str(args.init)}, out)
    print(json.dumps(dict(model.fit, out=str(out), gain=[round(float(g), 4) for g in gain])))


if __name__ == '__main__':
    main()
