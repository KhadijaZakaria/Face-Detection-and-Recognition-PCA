# Dataset description

**Dataset:** FEI Face Database (Centro Universitario da FEI, Brazil) - original images.
**Content:** 40 subjects x up to 14 images, colour JPEG, 640x480. Frontal and rotated views
with varying expression. Images used per subject: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].
**Total images used:** 400.

## Preprocessing
1. Convert to grayscale.
2. Face crop with OpenCV Haar cascade (largest face); center-crop fallback when no face is found.
3. Resize to 100x100 pixels.
4. Histogram equalization: True.
5. Scale pixel values to [0, 1]. The mean face / centering is computed on the training set only.
Eye-based alignment was not applied.

## Split (seed 42)
- 5 identities held out as impostors (never seen in training): 50 images.
- Remaining 35 identities, stratified per person:
  train 245, validation 35, test 70 images.
- Leakage control: no image appears in more than one split; every test identity is in train;
  impostor identities are absent from train/val/test; mean face computed from train only.

## Face detected by Haar cascade (rest used center-crop fallback)
{
  "train": 87.3,
  "val": 94.3,
  "test": 82.9,
  "impostor": 84.0
}
