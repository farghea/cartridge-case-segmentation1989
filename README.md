# Automatically Masking Cartridge Cases

Automatic masking of the primer region on 2D microscope images of fired 9 mm cartridge cases:

| # | Region | Colour | How it is obtained |
|---|---|---|---|
| 1 | Breech-face impression | red | U-Net class 1 |
| 2 | Aperture shear | green | striated (strongly oriented) texture next to the firing-pin aperture, experimental |
| 3 | Firing-pin shear | purple | round core of the firing-pin impression (largest inscribed circle) |
| 4 | Firing-pin impression | light blue | part of the impression extending beyond the round core |
| 5 | Firing-pin drag | blue arrow | from the core centre to the tip of that extension |

A U-Net segments the breech face and the firing pin. The other regions are derived from that
segmentation with simple, explainable geometry (`src/regions.py`). SAM2 is evaluated as a
comparison model. The short report is in `report/`.

## Data

- **Images:** 2D reflectance-microscopy photos of fired 9 mm cartridge cases from the
  [NIST Ballistics Toolmark Research Database](https://tsapps.nist.gov/NRBTD/).
- **Ground-truth masks:** hand-drawn breech-face and firing-pin masks published by the University
  of Dundee for 1,703 NIST images (DOI [10.15132/10000262](https://doi.org/10.15132/10000262), CC BY 4.0).
- **Subset used:** 398 images (235 cartridge cases) from Cary Persistence (Ruger P89),
  De Kinder (Sig Sauer P226), Fadul (Ruger P95), Hamby (Hi-Point C9) and NBIDE. That is enough to
  demonstrate the method. The download script fetches more if wanted.

The full project folder, including the data, trained models and all outputs, is shared on
[Google Drive](https://drive.google.com/drive/folders/1AtTuZv1DZbSiyn_hxzpVroC3CcQ-5mZ8?usp=sharing).
The Git repository holds the code, the report and sample outputs.

### Split (leakage-free, reproducible)

Every case was photographed under two lightings (R and S). The official Dundee split puts the two
photos of 374 of its ~895 cases into different splits, so a test photo's twin can be seen in
training. Here both photos of a case always stay together:

- **Test:** about 15% of cases, never used for training or model selection.
- **Cross-validation:** the rest, in 4 folds.
- **Assignment:** a SHA-256 hash of (seed 42, case name), so it is identical on every run and
  does not change when more images are added.

## Method

1. **Pre-processing** (`src/prepare_data.py`): photos are converted to grayscale and resized to
   512x512, the resolution at which the Dundee masks were drawn. The masks are merged into one
   label map (0 background, 1 breech face, 2 firing pin).
2. **U-Net** (`src/train_unet.py`): ResNet-34 encoder pretrained on ImageNet, loss =
   cross-entropy + Dice, AdamW, cosine schedule, mixed precision, batch size 8.
   - Augmentation, geometric (photo and label): mirror, full rotation, zoom, stretch, shear, shift.
   - Augmentation, photometric (photo only): brightness, contrast, gamma, CLAHE, blur, noise.
   - Training resumes from `last.pt` after an interruption.
3. **Model selection** (`src/hparam_search.py`): learning rate {1e-4, 3e-4, 1e-3} x dropout
   {0, 0.2} on fold 0, 20 epochs each. The best setting is then trained on all 4 folds for 40
   epochs (`src/run_cv.sh`).
4. **Test prediction** (`src/predict_unet.py`): the 4 fold models are averaged (ensemble), each
   with a horizontal-flip copy.
5. **Five regions** (`src/regions.py`): geometry is computed in the photo's true 4:3 shape (the
   512x512 grid squeezes it), then mapped back.
6. **SAM2 comparison** (`src/sam2_segmind.py`): SAM2 run through the Segmind hosted API, with
   point prompts taken from the ground-truth masks. This is a best-case result for SAM2, since
   it is given the object's location. Details and cost: `report/sam2_notes.md`.

### Why U-Net

U-Net is the established architecture for this exact task. Le Bouthillier et al. (2023) trained
U-Net models to locate the breech-face and firing-pin regions on 1,195 9 mm cartridge-case images
and reported about 95.6% IoU (breech face) and 95.9% IoU (firing pin). The Dundee group also used
U-Net (with Dense U-Net and DeepLabv3+) on the masks used here. U-Net therefore gives a strong,
well-documented baseline that can be compared directly with published work.

## Results (held-out test set, 69 images, 4-fold ensemble)

| Method | Region | Dice (mean ± std) | IoU (mean ± std) | Pixel ROC AUC |
|---|---|---|---|---|
| U-Net | Breech face | 0.977 ± 0.008 | 0.955 ± 0.015 | 0.9993 |
| U-Net | Firing pin | 0.972 ± 0.013 | 0.946 ± 0.024 | 0.9995 |
| SAM2 (prompts from ground truth) | Breech face | 0.876 ± 0.075 | 0.787 ± 0.109 | – |
| SAM2 (prompts from ground truth) | Firing pin | 0.844 ± 0.097 | 0.742 ± 0.145 | – |

Selected setting: learning rate 1e-4, no dropout (all six settings were within 0.003 Dice).
Per-firearm scores are in `report/per_firearm.csv`; the full write-up is `report/report_short.pdf`.

## Assumptions and edge cases

- **Calibre and image type:** one calibre (9 mm) and one image type (2D reflectance photos at
  NIST's resolution). Other calibres or 3D renderings were not tested.
- **Round firing pins:** the firearms in this subset have round firing pins, so the
  light-blue region and the drag arrow are usually empty. That is the correct output when no drag
  is present. The logic is meant for elongated (e.g. Glock-style) impressions.
- **Simplified labels:** the human masks are drawn as near-perfect circles. Where the impression
  has a notch (drag or aperture mark), the U-Net often includes it, which counts as an "error"
  against the circular label.
- **Aperture shear (green):** experimental. No labels exist for it, so it is not scored.
- **Lighting:** dark (S-lighting) photos are handled by photometric augmentation. Very dark or
  over-exposed photos remain the hardest cases.

## Repository layout

```
src/prepare_data.py    pair NIST photos with Dundee masks, 512x512 cache, leakage-free split
src/download_nist.py   polite, resumable NIST photo downloader
src/train_unet.py      U-Net training (augmentation, resumable)
src/hparam_search.py   learning-rate x dropout search on fold 0
src/run_cv.sh          search + 4-fold cross-validation
src/predict_unet.py    4-fold ensemble prediction on the test set
src/regions.py         the five regions derived from the segmentation
src/sam2_segmind.py    SAM2 comparison through the Segmind API (sam2_tune.py: prompt-strategy check)
src/evaluate.py        Dice / IoU of any folder of predictions
src/make_figures.py    report figures, tables and side-by-side images
report/                report_short.pdf (+ LaTeX source, figures, score tables)
samples/               side-by-side example outputs
```

## How to run

```bash
conda create -n cartridge python=3.11 -y && conda activate cartridge
pip install -r requirements.txt

# 1. data: put the Dundee masks in data/dundee/{Train,Validate,Test}, then download the NIST photos
ls data/dundee/*/*BreechFace/*.png | sed -E "s/.*_ImageName-//; s/\.png$//" | sort -u > data/dundee_image_names.txt
python src/download_nist.py data/dundee_image_names.txt data/nist/images data/nist/nist_index.csv   # polite, resumable; stop any time
python src/prepare_data.py           # -> data/prepared (images, labels, splits.csv)

# 2. U-Net: search + 4-fold cross-validation, then predict the test set
bash src/run_cv.sh
python src/predict_unet.py

# 3. SAM2 comparison (optional; needs a Segmind key: copy .env.example to .env and fill it in)
python src/sam2_segmind.py --split test --dry-run     # shows the number of calls and the cost
python src/sam2_segmind.py --split test

# 4. scores, figures and side-by-side images
python src/evaluate.py --pred runs/unet/test/pred --split test
python src/make_figures.py           # -> report/figures, report/*.tex tables, outputs/side_by_side
cd report && tectonic report_short.tex     # or pdflatex report_short.tex
```

## Outputs

- **`samples/`:** six side-by-side examples (the 3 best and 3 worst test images): original |
  automatic five-region mask | ground truth.
- **`outputs/side_by_side/`:** the same for all 69 test images (generated; on Google Drive, not in Git).
- **`report/`:** the short report (`report_short.pdf`, built from `report_short.tex` with any LaTeX engine), its figures, and
  `results.json` / `per_image.csv` / `per_firearm.csv` with all scores.

## References

1. Le Bouthillier et al. (2023). *Automated detection of regions of interest in cartridge case
   images using deep learning.* Journal of Forensic Sciences, 68(6).
   https://doi.org/10.1111/1556-4029.15319
2. Mookiah, M. R. K., Puch-Solis, R., Santo, F. T., Ajala, B., Nic Daeid, N. (2024).
   *Segmentation masks for breech and firing-pin areas for a NIST dataset of firearm cartridge
   case images.* University of Dundee. https://doi.org/10.15132/10000262
3. NIST Ballistics Toolmark Research Database. https://tsapps.nist.gov/NRBTD/
4. Ravi, N., et al. (2024). *SAM 2: Segment Anything in Images and Videos.* arXiv:2408.00714.
5. Ronneberger, O., Fischer, P., Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical
   Image Segmentation.* MICCAI.

## Acknowledgements

Development was assisted by Claude (Anthropic) as an AI coding assistant.
