# Final results

Final method: BetaNet trained for 60 epochs, a safer inversion when restoring (haze removal capped by the
darkest pixels, the weak red channel smoothed using green, white-balance gain capped), then a small touch-up
network (one colour matrix and tone curve per photo, 0.1 M parameters) trained on UIEB photo/reference pairs.

![](method.png)

## Scores

- **First model:** BetaNet trained for 40 epochs, physics only
- **Improved model:** trained for 60 epochs on more data, with the safer restoration step
- **Final model:** the improved model plus the colour touch-up network

![](scores.png)

| | PSNR ↑ | ΔE ↓ | Grey chart ↓ |
|---|---|---|---|
| First model | 18.0 | 13.9 | 11.4° |
| Improved model | 19.1 | 12.2 | 10.5° |
| **Final model** | **21.7** | **9.7** | **4.9°** |
| Touch-up only, no physics (control) | 22.6 | 10.2 | 10.3° |

PSNR and ΔE (CIEDE2000) are on the 90 UIEB test photos against their reference images. Grey chart is how far
the grey patches are from neutral, on 2 real Sea-thru frames, so treat it as indicative. The control scores
well on UIEB because it learns UIEB's editing style, but it does not improve the real dive charts and gives
no water coefficients.

On 654 synthetic test images (simulated water, true answer known) PSNR goes from 14.5 (raw) to 20.3, against
25.1 when the true water coefficients are used. Median error of the predicted attenuation fell from 19 % to
16 % with the longer training.

## Examples

![](before_after.png)

The reference column is the UIEB reference image. The bottom row is a real dive with a colour chart, where
there is no reference image.

## More examples

![](more_examples_1.png)

![](more_examples_2.png)

UIEB test photos 0–11 in order, not hand-picked (val #N is the photo number). The tag on each result is its
colour difference from the reference (ΔE, lower is better).

## Real dives

![](real_dives.png)

Sea-thru dives, never used to train the touch-up, with classical Sea-thru for comparison.

## The fins photo

The first model turned this photo cyan with red specks. There is almost no red light in it, and the model
removed about 16× more red haze than the photo contained, so red was erased. White balance then amplified
the leftover noise into red specks.

![](fins_diagnosis.png)

![](red_specks_fix.png)

The physics fixes remove most of the specks but can only make the fins neutral. The yellow in the final
output comes from the touch-up, so it is a learned guess, not recorded light.

## More

- [25 test photos](../figures/8_review2_day3_touchup/gallery/) (the first 25, not hand-picked) and [all real dives](../figures/8_review2_day3_touchup/)
- [docs/MODELS.md](../docs/MODELS.md): every model we trained, including the ones that did not help
- [figures/](../figures/README.md): earlier versions
