# Underwater image restoration: physics + learning

OE5510 (Machine Learning for Ocean Engineering), Group 4.

Water absorbs red light first and adds a haze, so underwater photos look blue-green. BetaNet takes a photo
and a range map and predicts the water's properties (attenuation, backscatter, veiling light and sunlight
colour, per R, G, B). The photo is restored by inverting the physical image-formation model, and a small
touch-up network then corrects the colour that physics cannot recover.

![](final_results/raw_vs_final.png)

ΔE is the colour difference from the reference photo (lower is better). The bottom photo is from a real dive with a
colour chart; there is no reference, so the score is how far the grey patches are from neutral.

**Results: [final_results/](final_results/)**

## Folders

| | |
|---|---|
| [final_results/](final_results/) | final figures and numbers |
| [src/](src/) | model, physics, training, evaluation and figure scripts |
| [results/](results/) | training logs and evaluation metrics (JSON) for every run |
| [figures/](figures/) | all figures, including earlier versions, numbered in the order they were made ([index](figures/README.md)) |
| [docs/](docs/) | every trained model and what changed ([MODELS.md](docs/MODELS.md)), literature notes ([research_notes.md](docs/research_notes.md)) |

## Data

- NYU Depth v2: in-air photos with depth, used to make synthetic underwater training images
- UIEB: real underwater photos with reference images
- Sea-thru: real dives with measured range and colour charts

The classical Sea-thru baseline uses the implementation from the De-water repository (`src/run_classical_seathru.py`).

Datasets and model checkpoints are not in the repo (size). `src/download_data.py` fetches the datasets from Hugging Face.

## Running

Needs PyTorch, torchvision, numpy, opencv-python, scikit-image, matplotlib, transformers, huggingface_hub, pyarrow.

```bash
cd src
python download_data.py nyu uieb seathru
python prep_nyu.py && python prep_nyu_more.py && python prep_seathru.py && python prep_uieb.py

# BetaNet
python train.py --model beta --name baseline_v1_60ep_bigdata --data train_big --nval 288 --epochs 60 --murky-keep 0.4

# touch-up network on top of the physics output
python day3_touchup.py cache
python day3_touchup.py train day3a_touchup_global
python day3_touchup.py eval
```
