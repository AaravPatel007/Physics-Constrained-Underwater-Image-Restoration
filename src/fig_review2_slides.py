"""Slide-shaped figures for the Review 2 talk (Method 1, work since Review 1) -> figures/9_review2_slides/
  physics_fixes_fins.png        fins photo, same network before / after the physics fixes, + zoom on the specks
  fins_red_fog_diagnosis.png    light in the photo vs fog the model removed, per channel (why red was erased)
  physics_fixes_examples.png    3 UIEB val photos, before / after the physics fixes (same network)
  final_method_examples.png     Review 2 (29 Oct) | 60 ep + physics fixes | + touch-up | reference (3 UIEB + 1 Sea-thru)
  results_bars.png              UIEB PSNR / ΔE and grey-chart error for the three stages
Photos come from the first 25 UIEB val photos (the fixed gallery set). Numbers on the bar chart are read from
results/review2_day1/eval.json and results/review2_day3_touchup/eval.json.

  python fig_review2_slides.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from day3_touchup import CACHE, load_touchup, run_full, u8
from eval_day1 import to_np
from eval_real import CHARTS, chart_error, predict, t
from eval_synth import load
from fig_results import srgb
from metrics import full_reference
from physics import srgb_to_linear
from safe_restore import CURRENT_RECIPE, safe_restore
from vizstyle import INK, INK2, MUTED, no_axes, plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures" / "9_review2_slides"
REV1 = dict(use_cap=False, use_smooth=False, wb="gray")  # the recipe shown on 29 Oct (fog removal + gray-world)
# The 29 Oct talk is called "Review 2" on these slides (the course's numbering); the deck is for Review 3.
STAGE = ["Review 2\n(40 epochs)", "60 epochs +\nphysics fixes", "+ touch-up\n(final)"]
BLUES = ["#c4c4c4", "#8c8c8c", "#1f3b5c"]  # greys for earlier stages, the deck's navy accent for the final
plt.rcParams.update({"font.family": "Liberation Sans", "axes.titleweight": "normal", "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white"})  # Arial metrics, as the deck


def tag(ax, s, size=12):
    ax.text(0.02, 0.04, s, transform=ax.transAxes, fontsize=size, color="white",
            bbox=dict(facecolor="black", alpha=0.6, pad=3, lw=0))


def restore(net, raw_u8, z, **kw):
    I = srgb_to_linear(t(raw_u8 / 255.0))
    zt = t(np.clip(z.astype(np.float32), 0.1, 30)[..., None])
    p, _ = predict(net, I, zt)
    return np.clip(to_np(safe_restore(I, zt, p, **kw)[0]), 0, 1)


def de(o, ref_u8):
    return full_reference(o, ref_u8 / 255.0)["de2000"]


@torch.no_grad()
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    v0, v1 = load("baseline_v0_40ep")[0], load("baseline_v1_60ep_bigdata")[0]
    tu = load_touchup("day3a_touchup_global")[0]
    c = np.load(CACHE)
    zs = np.load(ROOT / "results" / "review2_day1" / "uieb_val_dav2.npz")
    depth = lambda i: zs["z"][i] if "z" in zs.files else zs[f"z_{i}"]  # noqa: E731
    raw = lambda i: c[f"va_raw_{i}"]  # noqa: E731
    ref = lambda i: c[f"va_ref_{i}"]  # noqa: E731

    # 1. fins: same network (v1), before vs after the physics fixes, + zoom on the coral where the specks are
    i = 2
    ims = [raw(i) / 255.0, restore(v1, raw(i), depth(i), **REV1), restore(v1, raw(i), depth(i), **CURRENT_RECIPE)]
    H, W = ims[0].shape[:2]
    y0, y1, x0, x1 = int(0.05 * H), int(0.55 * H), int(0.0 * W), int(0.38 * W)
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.2), gridspec_kw=dict(height_ratios=[1, 1.15]))
    heads = ["Raw photo", "Before fixes", "After physics fixes"]
    for k, im in enumerate(ims):
        no_axes(axs[0, k]), axs[0, k].imshow(im)
        axs[0, k].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.5, ls="--"))
        axs[0, k].set_title(heads[k], fontsize=16)
        no_axes(axs[1, k]), axs[1, k].imshow(im[y0:y1, x0:x1], interpolation="nearest")
    tag(axs[1, 1], "red specks: noise × white balance", 13)
    tag(axs[1, 2], "specks greatly reduced", 13)
    axs[1, 0].set_ylabel("zoom", fontsize=13, color=INK2)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    fig.savefig(FIG / "physics_fixes_fins.png", dpi=150)
    plt.close(fig)

    # 2. why: light in the photo vs fog removed (fins photo, 60-epoch model; docs/review2_plan.md table)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    photo, fog = [0.0003, 0.26, 0.23], [0.0049, 0.011, 0.013]
    xs = np.arange(3)
    ax.bar(xs - 0.2, photo, 0.38, color="#9a9890", label="light in the photo")
    ax.bar(xs + 0.2, fog, 0.38, color="#b23a32", label="fog the model removed")
    ax.set_yscale("log"), ax.set_ylim(1e-4, 1)
    ax.set_xticks(xs, ["Red", "Green", "Blue"], fontsize=13)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ["0.0001", "0.001", "0.01", "0.1", "1"])
    ax.annotate("16× too much\n→ red erased", (0.2, 0.0049), (0.55, 0.0012), fontsize=13, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK2), ha="left")
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title("Fins photo: what the model removed", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / "fins_red_fog_diagnosis.png", dpi=180)
    plt.close(fig)

    # 3. physics fixes on 3 more photos (same network v1, before vs after)
    rows = [18, 22, 1]
    fig, axs = plt.subplots(len(rows), 3, figsize=(12, 2.85 * len(rows)))
    for r, i in enumerate(rows):
        before, after = restore(v1, raw(i), depth(i), **REV1), c[f"va_d1b_{i}"] / 255.0
        for k, (im, lab) in enumerate([(raw(i) / 255.0, None), (before, f"ΔE {de(before, ref(i)):.1f}"),
                                       (after, f"ΔE {de(after, ref(i)):.1f}")]):
            no_axes(axs[r, k]), axs[r, k].imshow(im)
            if lab:
                tag(axs[r, k], lab)
            if r == 0:
                axs[r, k].set_title(heads[k], fontsize=16)
    fig.tight_layout(h_pad=0.5, w_pad=0.5)
    fig.savefig(FIG / "physics_fixes_examples.png", dpi=150)
    plt.close(fig)

    # 4. final method: Review 1 | v1 + physics fixes | + touch-up | reference, 3 UIEB + 1 Sea-thru chart frame
    rows = [2, 13, 19]
    cols = ["Raw photo", "Review 2", "60 ep + physics fixes", "+ touch-up (final)", "Reference"]
    fig, axs = plt.subplots(4, 5, figsize=(16, 9.6))
    for r, i in enumerate(rows):
        d1b = c[f"va_d1b_{i}"]
        outs = [raw(i) / 255.0, restore(v0, raw(i), depth(i), **REV1), d1b / 255.0, run_full(tu, d1b, raw(i)),
                ref(i) / 255.0]
        for k, im in enumerate(outs):
            no_axes(axs[r, k]), axs[r, k].imshow(np.clip(im, 0, 1))
            if 0 < k < 4:
                tag(axs[r, k], f"ΔE {de(np.clip(im, 0, 1), ref(i)):.1f}")
            if r == 0:
                axs[r, k].set_title(cols[k], fontsize=15)
    d = np.load(ROOT / "data" / "seathru_small.npz")
    name = "D1/T_S03272"
    j = [str(n) for n in d["names"]].index(name)
    lin = np.clip(d[f"lin_{j}"] / np.percentile(d[f"lin_{j}"], 99.5), 0, 1)
    z = d[f"gt_{j}"].copy()
    z[~(z > 0.1)] = np.nanmax(z)
    I, zt = t(lin), t(z[..., None])
    sea = [srgb(lin)]
    for net, kw in [(v0, REV1), (v1, CURRENT_RECIPE)]:
        p, _ = predict(net, I, zt)
        sea.append(np.clip(to_np(safe_restore(I, zt, p, **kw)[0]), 0, 1))
    sea.append(run_full(tu, u8(sea[2]), u8(sea[0])))
    for k, im in enumerate(sea):
        no_axes(axs[3, k]), axs[3, k].imshow(np.clip(im, 0, 1))
        e = chart_error(srgb_to_linear(t(np.clip(im, 0, 1)))[0].permute(1, 2, 0).cpu().numpy(), CHARTS[name])
        tag(axs[3, k], f"grey error {e:.1f}°")
    no_axes(axs[3, 4])
    axs[3, 4].text(0.5, 0.5, "real dive (Sea-thru)\nno reference photo:\ngrey chart should\nbe neutral (0°)",
                   ha="center", va="center", fontsize=13, color=INK2, transform=axs[3, 4].transAxes)
    fig.tight_layout(h_pad=0.5, w_pad=0.5)
    fig.savefig(FIG / "final_method_examples.png", dpi=130)
    plt.close(fig)

    # 5. bar chart: three stages on real photos
    e1 = json.load(open(ROOT / "results" / "review2_day1" / "eval.json"))
    e3 = json.load(open(ROOT / "results" / "review2_day3_touchup" / "eval.json"))
    u0 = e1["uieb"]["beta_rgbd"]["summary"]["current (gray-world)"]
    s3 = e3["summary"]
    ch0 = e1["charts"]["beta_rgbd"]["SfM range"]
    ch3 = e3["charts"]["SfM range"]
    grey = [np.mean([ch0[n]["current (gray-world)"] for n in ch0]),
            np.mean([ch3[n]["Day 1b"] for n in ch3]), np.mean([ch3[n]["day3a_touchup_global"] for n in ch3])]
    panels = [("Colour error ΔE  (lower = better)", [u0["de2000"], s3["Day 1b"]["de2000"],
                                                     s3["day3a_touchup_global"]["de2000"]], "{:.1f}"),
              ("PSNR, dB  (higher = better)", [u0["psnr"], s3["Day 1b"]["psnr"], s3["day3a_touchup_global"]["psnr"]],
               "{:.1f}"),
              ("Grey-chart error, °  (lower = better)", grey, "{:.1f}°")]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
    for ax, (ti, vals, fmt) in zip(axs, panels):
        ax.bar(range(3), vals, 0.62, color=BLUES, edgecolor="none")
        for x, v in enumerate(vals):
            ax.text(x, v * 1.02, fmt.format(v), ha="center", va="bottom", fontsize=15,
                    fontweight="bold" if x == 2 else "normal", color=INK)
        ax.set_xticks(range(3), STAGE, fontsize=11.5)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        ax.set_title(ti, fontsize=14)
    axs[0].text(0, -0.3, "UIEB: 90 test photos (left and middle)", transform=axs[0].transAxes, fontsize=11,
                color=MUTED)
    axs[2].text(0, -0.3, "Sea-thru: 2 real chart frames", transform=axs[2].transAxes, fontsize=11, color=MUTED)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIG / "results_bars.png", dpi=170)
    plt.close(fig)
    print("Review 1 / fixes / final:", [round(v, 2) for _, vals, _ in panels for v in vals])
    print(FIG)


# Equations of the restoration and the three fixes, as implemented in safe_restore.py (CURRENT_RECIPE):
# fog cap = 1st percentile of the photo per range bin, reverse cumulative min over range, + 3 noise stds;
# smoothing = guided filter (3x3 patch) from the most trusted channel, blended by the per-pixel SNR weight;
# white balance = shades-of-gray (p = 4) over pixels trusted in all channels, gain clipped to [1/16, 16].
EQS = {
    "eq_inversion": r"$\hat J_c=\big(I_c-\hat B_c(z)\big)\,e^{\beta^D_c z},\quad \hat B_c(z)=B^\infty_c\big(1-e^{-\beta^B_c z}\big)$",
    "eq_fog_cap": r"$\hat B_c(z)\;\le\;\min_{z'\ge z}\,P_{1\%}\big(I_c\mid z'\big)+3\sigma_c$",
    "eq_smoothing": r"$\tilde D_R=w\,D_R+(1-w)\,(a\,D_G+b)$",
    "eq_white_balance": r"$g_c=\mathrm{clip}\!\Big(\tfrac{\bar m}{m_c},\tfrac{1}{16},16\Big),\quad m_c=\big\langle J_c^{4}\big\rangle_{\mathrm{signal}}^{1/4}$",
}


def equations():
    """pdflatex (standalone) -> transparent PNG, as in fig_slides_formulation.py (matplotlib usetex needs cm-super)."""
    import subprocess
    import tempfile
    eq_dir = FIG / "equations"
    eq_dir.mkdir(parents=True, exist_ok=True)
    head = (r"\documentclass[border=2pt]{standalone}\usepackage{amsmath,amssymb}\usepackage{xcolor}"
            r"\begin{document}\color[HTML]{1A1A1A}\Large ")
    for name, tex in EQS.items():
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "eq.tex").write_text(head + tex + r"\end{document}")
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "eq.tex"], cwd=tmp,
                           check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["pdftocairo", "-png", "-transp", "-r", "600", "-singlefile", "eq.pdf",
                            str(eq_dir / name)], cwd=tmp, check=True)
    print(eq_dir)


if __name__ == "__main__":
    import sys
    equations()
    if "--eq-only" not in sys.argv:
        main()
