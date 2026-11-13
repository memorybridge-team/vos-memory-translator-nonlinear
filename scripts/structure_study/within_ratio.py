"""CPU, read-only: per-channel ratio of spatial spread around each record mean (vm definition) and global std,
for ridge, tf and ftt on fit-split records. No GPU."""
import os, sys, numpy as np, torch
from pathlib import Path
from vos_memory_inspector.translator_artifact import load_learned_translator
torch.set_num_threads(8)
R = Path("/workspace/cmmt-design-review-20261104/data/fit"); n = int(sys.argv[1])
meta = torch.load(R / "meta.pt", map_location="cpu", weights_only=False)
cond = meta["cond"].numpy().astype(bool)
idx = np.sort(np.random.default_rng(1).choice(len(cond), n, replace=False))
models = {"ridge": load_learned_translator(Path("/workspace/translator-refactor-20261112/runs/sb-tf/ridge.pth"), "ridge"),
          "tf": load_learned_translator(Path("/workspace/translator-refactor-20261112/runs/sb-tf/train/paired_translators.pt"), "transformer"),
          "ftt": load_learned_translator(Path("/workspace/translator-refactor-20261112/e2e/runs/e2e_tf_tgt/paired_translators.pt"), "transformer")}
REC = 64 * 64 * 64 * 2
fa, fb = os.open(R / "src_sp.i16", os.O_RDONLY), os.open(R / "tgt_sp.i16", os.O_RDONLY)
acc = {k: {g: dict(w_o=torch.zeros(64, dtype=torch.float64), w_t=torch.zeros(64, dtype=torch.float64)) for g in ("cond", "rest")} for k in models}
glob = {k: [] for k in models}; ys = []
with torch.no_grad():
    for i in idx:
        x = np.empty((64, 64, 64), np.int16); y = np.empty((64, 64, 64), np.int16)
        os.preadv(fa, [memoryview(x)], int(i) * REC); os.preadv(fb, [memoryview(y)], int(i) * REC)
        x = torch.from_numpy(x).view(torch.bfloat16).float()[None, None, None]; y = torch.from_numpy(y).view(torch.bfloat16).double()[0] if False else torch.from_numpy(y).view(torch.bfloat16).double()
        g = "cond" if cond[i] else "rest"
        for k, m in models.items():
            h = m.translate_tensors(x, torch.zeros(1, 1, 1, 256))[0][0, 0, 0].double()
            a = acc[k][g]
            a["w_o"] += (h - h.mean((1, 2), keepdim=True)).square().sum((1, 2))
            a["w_t"] += (y - y.mean((1, 2), keepdim=True)).square().sum((1, 2))
for k in models:
    for g in ("cond", "rest"):
        a = acc[k][g]; r = (a["w_o"] / a["w_t"]).sqrt()
        print(f"{k:5s} {g:4s} within-record std ratio out/target: median {r.median():.3f} [{r.min():.3f}, {r.max():.3f}]  vm gain median {1/r.median():.3f}")
print("records", n, "cond", int(cond[idx].sum()))
