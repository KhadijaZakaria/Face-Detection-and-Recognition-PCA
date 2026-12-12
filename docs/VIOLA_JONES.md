# Viola–Jones face detection: the mathematics behind this implementation

This document explains every component of `face_detection/` and the reasoning behind
each computational decision. Equation numbers match the docstrings in the code.
Reference: P. Viola and M. Jones, *Rapid Object Detection using a Boosted Cascade of
Simple Features*, CVPR 2001 (and the IJCV 2004 journal version).

```
image ──► grayscale ──► image pyramid ──► for every level:
                                           integral images II, II²
                                           all 24×24 windows (stride = step)
                                           variance check  (eq. 2)
                                           stage 1 → stage 2 → … → stage K   (cascade, eq. 5)
                                                each stage = AdaBoost vote of Haar stumps (eq. 3, 6)
          ◄── boxes in image coordinates ◄─ NMS + neighbour voting
```

---

## 1. Integral image (`integral_image.py`)

The integral image (summed-area table) of an image $I$ is

$$II(y,x)=\sum_{y'<y}\sum_{x'<x} I(y',x')$$

stored with a zero first row and column (shape $(H+1)\times(W+1)$). The sum of any
rectangle with top-left $(x,y)$, width $w$ and height $h$ then needs four look-ups:

$$S(x,y,w,h)=II[y{+}h,x{+}w]-II[y,x{+}w]-II[y{+}h,x]+II[y,x] \tag{1}$$

- **Cost.** Building $II$ is two cumulative sums, $O(HW)$, vectorised by NumPy. After that,
  every rectangle sum costs $O(1)$ whatever its size. This is what makes evaluating
  thousands of rectangle features per window affordable.
- **Padding.** The zero border removes every boundary special case from eq. (1).
- **Precision.** At detection time $II$ is `float64`: the squared-pixel table of a 640×480
  image reaches about $2\cdot10^{10}$, and the variance formula below subtracts two
  numbers of that size.

### Variance normalisation

Each window is normalised to zero mean and unit variance so that the detector ignores
global lighting. With a second integral image of $I^2$, mean and variance of a window
of $n=24^2$ pixels are also $O(1)$:

$$\mu=\frac{S(I)}{n},\qquad \sigma^2=\frac{S(I^2)}{n}-\mu^2 \tag{2}$$

Windows with $\sigma<1$ grey level (flat wall, saturated sky) are rejected before
stage 1. They cannot contain a face, and dividing by a tiny $\sigma$ would only amplify
noise. Training applies the same floor, so training and detection see identical values.

## 2. Haar-like features (`haar_features.py`)

A feature is a weighted sum of 2–4 adjacent rectangles. We use the five families of the
paper:

| type | unit cell | weights | face cue it can capture |
|---|---|---|---|
| `edge_h` | 2×1 | `[+1 \| −1]` | side of nose vs. eye socket |
| `edge_v` | 1×2 | `[+1 / −1]` | eye band darker than the cheeks |
| `line_h` | 3×1 | `[+1 \| −2 \| +1]` | bright nose bridge between dark eyes |
| `line_v` | 1×3 | `[+1 / −2 / +1]` | dark mouth / eye band |
| `diag` | 2×2 | `[+1 −1 / −1 +1]` | diagonal structure |

Stretching each unit cell to every size that fits and placing it at every position of
a 24×24 window gives **162,336 features**, the number quoted in the paper. A unit test
asserts this.

**Zero-sum weights.** In every family the weights multiplied by the rectangle areas sum
to zero. Therefore $f(aI+b)=a\,f(I)$: a constant brightness offset cancels, and

$$f(\text{normalised window})=\frac{f(\text{raw window})}{\sigma}$$

so detection never builds a normalised copy of a window. It divides the raw feature
value by $\sigma$ from eq. (2). Both identities are unit-tested.

**Corner encoding (main optimisation).** By eq. (1), each rectangle is ±1 times four
corners of $II$. Adjacent rectangles share corners, and after merging duplicates a
feature is a short list of (corner, coefficient) pairs: 6 corners for 2-rectangle
features, 8 for 3-rectangle and 9 for 4-rectangle. All features are stored as dense
arrays `corner_y, corner_x, coeff` of shape (F, 9) (padded with zero coefficients), so

$$f=\sum_{k=1}^{9}\text{coeff}_k\cdot II[\text{corner}_k]$$

is one *gather* plus one multiply-add, vectorised over all features and all samples.
A Haar feature is a **linear functional** of the image, so extracting F features from
N samples is a sparse matrix product. That is why full vectorisation is exact and
not an approximation.

### Feature pool

Training uses a uniform sub-sample of the full set: every position, but rectangle sizes
in steps of 2 unit cells (`size_step=2`), which gives **46,644 features**. Reasons:

- *Memory.* Training stores, per stage, the F×N feature matrix (float32) plus its sort
  order (uint16) and a tie mask (bool): 7 bytes per (feature, sample). With N ≈ 8,400
  samples, the full set would need 9.5 GB; the sub-sampled pool needs 2.7 GB.
- *Time.* A boosting round is O(F·N). The 3.5× smaller pool makes it 3.5× faster.
- *Accuracy cost.* Neighbouring sizes produce strongly correlated features (an 8-pixel
  and a 10-pixel eye band respond almost identically), so the pool loses very little.
  `--size-step 1` in `scripts/train_detector.py` trains on all 162,336 features if more
  RAM is available.

## 3. Weak classifier: decision stump (`weak_classifier.py`)

$$h(x)=\begin{cases}1 & \text{if } p\,f(x)<p\,\theta\\ 0&\text{otherwise}\end{cases} \tag{3}$$

with polarity $p\in\{+1,-1\}$ and threshold $\theta$.

**Exact optimal stump in O(N) per feature.** Sort the samples by $f$. Putting $\theta$
between the $k$-th and $(k{+}1)$-th sorted values classifies the first $k$ as "below".
With $T^\pm$ the total positive/negative weight and $S^\pm_k$ the positive/negative weight
among the first $k$:

$$e_k(p{=}{+}1)=S^-_k+(T^+-S^+_k),\qquad e_k(p{=}{-}1)=S^+_k+(T^--S^-_k) \tag{4}$$

Writing the signed weights $s_i=+w_i$ (face), $-w_i$ (non-face) and $C_k=\sum_{i\le k}s_{(i)}=S^+_k-S^-_k$,
eq. (4) simplifies to

$$e_k(+1)=T^+-C_k,\qquad e_k(-1)=T^-+C_k$$

so a **single gather and cumulative sum** per feature gives the error of every threshold
and both polarities. This halved the cost of a boosting round in our measurements (see
"Optimisation results" below).

- **Sort once per stage, not once per round.** AdaBoost changes the sample weights
  every round but never the feature values. Sort orders are computed once per stage.
  Each round is then O(F·N) instead of O(F·N log N).
- **Ties.** $\theta$ must lie strictly between two *different* values. Splits inside a run
  of equal values are masked out. A test compares the result with a brute-force search
  over every feature, threshold and polarity on data full of ties.

## 4. AdaBoost: one strong classifier (`adaboost.py`)

For m positives and l negatives:

1. initialise $w_i = \frac{1}{2m}$ (faces) or $\frac{1}{2l}$ (non-faces): both classes start with equal total weight;
2. each round $t$: normalise $w$; choose the stump $h_t$ with the lowest weighted error $e_t$;
3. $\beta_t=\frac{e_t}{1-e_t}$, $\alpha_t=\log\frac1{\beta_t}$;
4. $w_i\leftarrow w_i\,\beta_t^{\,1-\epsilon_i}$ with $\epsilon_i=0$ if sample $i$ is classified correctly.

Strong classifier:

$$H(x)=\left[\sum_t\alpha_t h_t(x)\ \ge\ \Theta\right] \tag{6}$$

Step 4 shrinks the weights of correctly classified samples ($\beta_t<1$), so later rounds
focus on the mistakes. $\alpha_t$ grows as $e_t$ shrinks, so accurate stumps get a bigger
vote. AdaBoost's own threshold is $\Theta=\tfrac12\sum_t\alpha_t$. In a cascade it is
lowered instead (next section).

## 5. Attentional cascade (`cascade.py`)

A window is a face only if every stage accepts it. Stage $i$ has detection rate $d_i$
and false-positive rate $f_i$, so the cascade's overall rates are

$$D=\prod_i d_i,\qquad F=\prod_i f_i \tag{5}$$

**Training (paper Table 2).** For each stage:

1. *Negatives (bootstrapping).* Run the cascade trained so far over face-free images at
   every scale and position, and collect the windows it still accepts: its current false
   positives. Stage 1 uses random windows. Each stage therefore trains on exactly the
   mistakes the previous stages make (`training_data.NegativeSource`).
2. *Positives.* Training faces the current cascade still accepts. A face rejected by an
   earlier stage can never reach this one.
3. Add AdaBoost rounds one at a time. After each round, set $\Theta_i$ to the largest
   value that keeps $d_i\ge0.995$ of the **validation** faces, and measure $f_i$ on
   **held-out** negatives.
4. Stop the stage when $f_i\le0.5$ (or after 200 features).

Training ends when $F\le10^{-6}$, or when the negative images contain too few false
positives left to train another stage. With limited negative material the second
condition is the one that ends training (see results).

Why it is fast: the first stages have 2–9 features and reject most background windows.
The detection funnel in the app shows this for every image.

## 6. Multi-scale detection (`sliding_window.py`)

**Pyramid.** To find a face of side $S$, shrink the image by $s=S/24$ so the face becomes
24×24. Scales are geometric, $s_k=s_{\min}r^k$, with scale factor $r$ (default 1.2).
Viola–Jones scaled the features instead of the image. Rescaling the image keeps every
feature exactly as learned and costs one $O(HW)$ integral image per level.

**Vectorised windows.** The window with top-left $(x,y)$ has flat index
$b=y(W{+}1)+x$ in the row-major integral image, and a feature corner $(c_y,c_x)$ lies at
$b+c_y(W{+}1)+c_x$. For a stage with T features and all n windows of a level:

$$v_{n,t}=\frac{1}{\sigma_n}\sum_{k}\text{coeff}_{t,k}\;II.\text{flat}[b_n+\text{off}_{t,k}]$$

is a single (n, T, 9) gather and contraction. There is no Python loop over windows or
features. Only the indices of surviving windows go to the next stage, so the large late
stages run on a tiny subset. A unit test checks that this path accepts exactly the same
windows as the training-time path.

**Stride.** `step` pixels at each level corresponds to $\text{step}\cdot s$ pixels in the
original image. Like the paper's $\Delta s$, the stride grows with the scale.

## 7. Grouping: NMS with neighbour voting (`nms.py`)

A true face triggers many nearby windows; a false positive usually triggers few.

1. Sort raw detections by confidence. Repeatedly take the best one and collect every
   remaining box with $\mathrm{IoU}>0.3$ into its cluster, where
   $\mathrm{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}$.
2. Keep the cluster only if it has at least `min_neighbors` other members (voting).
3. Report the confidence-weighted mean box of the cluster, which localises better than
   one window on the stride/scale grid.
4. Drop a kept box if more than 70 % of its area lies inside a stronger kept box ("face
   inside a face", which IoU misses when sizes differ a lot).

**Confidence.** For a window that passes every stage, the confidence is the mean
normalised stage margin $\frac{1}{K}\sum_i\frac{\text{score}_i-\Theta_i}{\sum_t\alpha_{i,t}-\Theta_i}\in(0,1]$:
how far inside every stage's accept region the window is. It ranks detections. It is
**not** a calibrated probability. The number of votes (neighbours) is the other evidence
reported for each face.

## 8. Training data and its limits

Under the subject-wise detector split (`data/detection/detector_subjects.json`, see
`docs/member2_face_detection.md` §3):

| | source |
|---|---|
| positives (train) | Member 1 `train.npz`, crops with `detected==True` of the 140 train subjects; mirror + 2 random copies (rotation ±8°, scale ±10 %, shift ±5 %, gamma 0.6–1.6) |
| positives (stage calibration) | crops of the 20 validation subjects (`train.npz`/`val.npz` rows), mirror |
| negatives | up to 3 FEI raw photos per train subject (face box masked, IoU ≤ 0.25; photos without a box are never used) + 23 face-free images from scikit-image/scikit-learn; gamma 0.6/1.6 and blur variants, mirror, 90° rotations; hard negatives are bootstrapped stage by stage |

Validation and test subjects take no part in training, calibration or mining. The counts of the
earlier preliminary model (1,470 crops → 5,880 windows, 55 source images → 624 variants) do not
apply to the new protocol; the model's `meta` records the actual numbers of each run.

**Why the augmentation (v1 → v2).** The first model (v1, not kept in the repository) used ±5 %
scale jitter and no photometric changes. It accepted faces only at near-perfect window
alignment: the ground-truth window of a missed face passed all 15 stages, but its
neighbours on the scan grid did not, so the face collected too few votes for NMS. It also
missed dark photos, because Member 1's crops are equalised one by one while detection
windows are not. v2 widens the geometric jitter to the scan grid's actual mismatch (the
1.2 pyramid ratio leaves up to ±10 % scale error) and adds random gamma, a monotonic
intensity change like the equalisation mismatch. On validation subjects under lighting
stress tests, v2 found 229 of 288 faces against v1's 210 (details in
`docs/member2_face_detection.md`).

**Preprocessing choice (measured, not assumed).** Member 1's crops are histogram-equalised
*per crop*, but a detector sees the whole image. We compared whole-image preprocessing
options by the RMS difference (after variance normalisation) between a 24×24 window cut
from the preprocessed photo and the corresponding training crop, over the 122 photos with
ground truth:

| detection-time preprocessing | RMS difference (σ units) |
|---|---|
| **none (variance normalisation only)** | **0.211** |
| CLAHE 4×4, clip 2 | 0.263 |
| CLAHE 8×8, clip 2 | 0.286 |
| global histogram equalisation | 0.361 |

The detector therefore uses plain variance normalisation, as in the original paper.

**Framing.** Positives inherit the framing of Member 1's crops (a square from the eyebrows to
the chin). Detections use the same framing, so `extract_face` on a detection yields
a crop in the same format as `data/processed`.

## 9. Optimisation results (measured on the 2-core workspace)

| what | before | after | how |
|---|---|---|---|
| one AdaBoost round (46,644 features × 8,000 samples) | 6.3 s | **2.2 s** | eq. (4) rewritten as one signed cumulative sum; float32 gathers |
| sorting per round | O(F·N log N) | **once per stage** | sample order never changes inside a stage |
| training memory | out of memory (> 7 GB) | **≈ 3.7 GB peak** | sorted values not stored (read back via `order`), previous stage freed before mining |
| feature extraction | Python loop over rectangles | **one gather + einsum** | corner encoding (section 2) |
| feature pool | 162,336 | **46,644** | `size_step=2`; full pool still available (`--size-step 1`) |
| one pyramid level, 320×240 (64,449 windows) | ≈ 1,300 ms (per-window Python loops, measured on 3,000 windows) | **7 ms** | vectorised windows + survivor indexing (section 6) |
| full 640×480 image (14 levels, 281,678 windows) | — | **40 ms** (step 1), **20 ms** (step 2) | the above + variance rejection + small early stages |

Full v2 training: 16 stages, 286 features, **26 minutes** on 2 CPU cores.
