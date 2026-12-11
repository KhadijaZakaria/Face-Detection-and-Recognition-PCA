# Dataset description

**Dataset:** FEI Face Database (Centro Universitario da FEI, Brazil) - original images.
**Content:** 200 subjects x up to 14 images, colour JPEG, 640x480. Frontal and rotated views
with varying expression. Images used per subject: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14].
**Total images used:** 2800.

## Preprocessing
1. Convert to grayscale.
2. Face crop with OpenCV Haar cascade (largest face); center-crop fallback when no face is found.
3. Resize to 100x100 pixels.
4. Histogram equalization: True.
5. Scale pixel values to [0, 1]. The mean face / centering is computed on the training set only.
Eye-based alignment was not applied.

## Split (seed 42)
- 20 identities held out as impostors (never seen in training): 280 images.
- Remaining 180 identities, stratified per person:
  train 1764, validation 252, test 504 images.
- Leakage control: no image appears in more than one split; every test identity is in train;
  impostor identities are absent from train/val/test; mean face computed from train only.

## Face detected by Haar cascade (rest used center-crop fallback)
{
  "train": 87.1,
  "val": 82.9,
  "test": 84.1,
  "impostor": 85.4
}
