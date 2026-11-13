"""Per-channel moment matching for a translator output, fitted on training records (fit split).
gain_c = std_target_c / std_out_c, applied as y = mu_t + gain * (h - mu_h). Writes gains.pt."""
import os, sys, numpy as np, torch
from pathlib import Path
from vos_memory_inspector.translator_artifact import load_learned_translator
R = Path("/workspace/cmmt-design-review-20261104/data/fit")
path, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
dev = torch.device("cuda")
model = load_learned_translator(Path(path), "transformer").to(dev).float().eval()
meta = torch.load(R / "meta.pt", map_location="cpu", weights_only=False)
total = len(meta["frame"]); rng = np.random.default_rng(0); idx = np.sort(rng.choice(total, n, replace=False))
RECORD = 64 * 64 * 64 * 2
fa, fb = os.open(R / "src_sp.i16", os.O_RDONLY), os.open(R / "tgt_sp.i16", os.O_RDONLY)
s = {k: torch.zeros(64, dtype=torch.float64, device=dev) for k in ("h", "hh", "t", "tt", "ht")}
cnt = 0
with torch.no_grad():
    for i in idx:
        x = np.empty((64, 64, 64), np.int16); y = np.empty((64, 64, 64), np.int16)
        os.preadv(fa, [memoryview(x)], int(i) * RECORD); os.preadv(fb, [memoryview(y)], int(i) * RECORD)
        x = torch.from_numpy(x).to(dev).view(torch.bfloat16).float()[None]; y = torch.from_numpy(y).to(dev).view(torch.bfloat16).float()[None]
        h = model.spatial(x).double(); y = y.double()
        s["h"] += h.sum((0, 2, 3)); s["hh"] += h.square().sum((0, 2, 3)); s["t"] += y.sum((0, 2, 3)); s["tt"] += y.square().sum((0, 2, 3)); s["ht"] += (h * y).sum((0, 2, 3))
        cnt += 4096
mh, mt = s["h"] / cnt, s["t"] / cnt
vh, vt = s["hh"] / cnt - mh ** 2, s["tt"] / cnt - mt ** 2
cov = s["ht"] / cnt - mh * mt
gain = (vt / vh).sqrt()
print("std ratio out/target: median %.4f min %.4f max %.4f" % tuple((1 / gain).quantile(torch.tensor([.5, 0., 1.], dtype=torch.float64, device=dev)).tolist()))
print("corr median %.4f" % (cov / (vh * vt).sqrt()).median().item())
torch.save(dict(mu_h=mh.float().cpu(), mu_t=mt.float().cpu(), gain=gain.float().cpu(), records=len(idx), source=path), out)
print("saved", out)
