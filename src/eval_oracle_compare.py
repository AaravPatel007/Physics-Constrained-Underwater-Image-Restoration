"""Review 2: compare Review 1 model, Review 1 + physics fixes and the final model against the oracle.

The oracle (physics inversion with the TRUE water coefficients) only exists on synthetic images, so this runs on the
654 NYU test rooms with the same random water (seed 2026) and noise (seed 7) as eval_day1.py / eval_synth_big.py.
Reference = the clean room. Metrics: PSNR and CIEDE2000 colour error (metrics.full_reference).

Rows:
  raw                         : the underwater image, no restoration
  review1                     : baseline_v0_40ep, plain inversion, divide by predicted sunlight E (as at Review 1)
  review1_plus_physics        : baseline_v0_40ep + Day 1 fixes (fog cap + red smoothing, divide by E), as in eval_day1.py
  physics_only_final_base     : baseline_v1_60ep_bigdata + Day 1b recipe (CURRENT_RECIPE, robust white balance)
  final                       : the above + day3a_touchup_global (the full method in use)
  oracle                      : true coefficients, plain inversion, divide by true E (the Review 1 oracle)
  oracle_plus_physics         : true coefficients + fog cap + red smoothing, divide by true E
Writes results/review2_oracle_compare/eval.json.
"""
import json
from pathlib import Path

import numpy as np
import torch

from day3_touchup import load_touchup, run_full, u8
from eval_day1 import to_np
from eval_synth import load
from metrics import full_reference
from physics import add_water, linear_to_srgb, sample_water, srgb_to_linear
from safe_restore import CURRENT_RECIPE, safe_restore
from train import load_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review2_oracle_compare"
DEV = "cuda"


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v0 = load("baseline_v0_40ep")[0]
    v1 = load("baseline_v1_60ep_bigdata")[0]
    touch, _, _ = load_touchup("day3a_touchup_global")
    rgb, depth = load_split("test")
    water = sample_water(len(rgb), DEV, torch.Generator().manual_seed(2026), low_red=0.0)
    gen = torch.Generator().manual_seed(7)
    res = {}

    def add(name, out_srgb, ref):
        for k, v in full_reference(out_srgb, ref).items():
            res.setdefault(name, {}).setdefault(k, []).append(float(v))

    for i in range(len(rgb)):
        J = srgb_to_linear(rgb[i:i + 1].to(DEV).permute(0, 3, 1, 2).float() / 255)
        z = depth[i:i + 1].to(DEV).float()[:, None]
        w = {k: v[i:i + 1] for k, v in water.items()}
        I, _, _ = add_water(J, z, w)
        I = (I + 0.005 * torch.randn(I.shape, generator=gen).to(DEV)).clamp(0, 1)
        ref = to_np(J)
        raw = to_np(I)
        add("raw", raw, ref)

        p0 = v0(I, z)
        add("review1", to_np(safe_restore(I, z, p0, use_cap=False, use_smooth=False, wb="E")[0].clamp(0, 1.5)), ref)
        add("review1_plus_physics", to_np(safe_restore(I, z, p0, use_cap=True, use_smooth=True, wb="E")[0].clamp(0, 1.5)), ref)

        p1 = v1(I, z)
        phys = to_np(safe_restore(I, z, p1, **CURRENT_RECIPE)[0])
        add("physics_only_final_base", phys, ref)
        add("final", run_full(touch, u8(phys), u8(raw)), ref)

        add("oracle", to_np(safe_restore(I, z, w, use_cap=False, use_smooth=False, wb="E")[0].clamp(0, 1.5)), ref)
        add("oracle_plus_physics", to_np(safe_restore(I, z, w, use_cap=True, use_smooth=True, wb="E")[0].clamp(0, 1.5)), ref)
        if i % 100 == 0:
            print(i, {k: round(float(np.mean(v["psnr"])), 2) for k, v in res.items()}, flush=True)

    summary = {k: {m: float(np.mean(x)) for m, x in v.items()} for k, v in res.items()}
    final_minus_oracle = np.array(res["final"]["psnr"]) - np.array(res["oracle"]["psnr"])
    out = {"n": len(rgb), "summary": summary,
           "final_beats_oracle_psnr_count": int((final_minus_oracle > 0).sum()),
           "per_image": res}
    (OUT / "eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
