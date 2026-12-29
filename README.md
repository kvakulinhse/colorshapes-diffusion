# Can a diffusion model count?

Ask for two red rings, one blue ring and a red triangle. If the triangle comes out blue, the image has the right number of objects and looks perfectly plausible. Did the model get the request right?

We built **ColorShapes** to study this question. We trained a small conditional diffusion model on synthetic images and varied the number of objects and the mix of colors and shapes. We expected accuracy to drop as the scenes got more complex. The answer depended on what we counted as a success.

[Presentation](presentation.pdf) · [Training notebook](ColorShapes_V4.ipynb) · [Analysis notebook](Accuracy_complexity_analysis.ipynb) · [Per-image results](samples.csv)

## What we found

With ordinary conditional sampling, the model got the total right in **274 of 876** images for familiar requests. Only **40 of 876** matched the full request. The distinction matters most when comparing scenes of different sizes.

![Object F1, total count error and exact match by requested count for four sampling strategies](complexity_analysis_upgraded_en.png)

Look at the leftmost and rightmost ends of the curves with care. Each strategy has just 8 images at one object and 290 at eight. There are many more ways to split eight objects across four types.

From four to eight requested objects, the exact match rate fell from **8.1% to 2.4%**, while mean object F1 went from **0.73 to 0.76**. A single wrong color helps explain how the two scores can move in opposite directions. With the correct total and one mismatch, F1 is 0.75 for four objects and 0.875 for eight. Both images fail exact match.

## The experiment

Each 64 × 64 image contains one to eight objects. The condition lists the counts of red rings, blue rings, red triangles and blue triangles, in that order. For example, the opening request is `(2, 1, 1, 0)`. The model chooses the positions. Each ring and triangle covers 84 pixels, so an object's area alone cannot identify its shape.

We trained a conditional U-Net for 40 epochs on 40,000 images. Of 494 possible count vectors, 438 appeared in training (ID). We held out the remaining 56 combinations (OOD). Each method used the same two initial noise samples per request and 50 DDIM steps, giving **3,952 generated images** in total.

| Sampling method | Mean F1, ID | Mean F1, OOD | Count MAE, ID | Exact matches, ID |
|---|---:|---:|---:|---:|
| Conditional | 0.748 | 0.747 | 0.994 | 40/876 |
| Compositional CFG | 0.616 | 0.621 | 1.416 | 2/876 |
| Sequential CFG | 0.609 | 0.607 | 1.611 | 4/876 |
| Joint CFG | 0.539 | 0.562 | 1.607 | 0/876 |

All four methods share one trained network. A mask distinguishes a hidden count from an explicit zero. Ordinary conditioning shows all four counts. Joint classifier-free guidance (CFG) doubles the change in noise prediction caused by showing the full request. Compositional CFG averages the guidance directions for individual positive counts. Sequential CFG shows ring counts for 25 steps, then uses joint guidance for the remaining 25.

Ordinary conditioning had the highest mean F1 on both splits. We tested one training run and a fixed guidance strength, so the ranking may change with other settings.

## How we scored the images

The detector groups connected pixels by color and compares each shape with a ring and a triangle template. Let N be the requested total, P the detected total and M the number of one-to-one matches by color and shape.

- **Count MAE** averages the absolute difference between N and P.
- **Object F1** is `2M / (N + P)`. Each image gets its own score. When combining groups, we weight the group means by their sample counts.
- **Exact match** requires all four counts to agree. Unidentified objects count toward P and rule out an exact match.

The detector can make mistakes when objects touch. These scores measure the composition it detects. They say little about the quality of the layout.

## How much overlap happens by chance?

We measured diversity with Shannon entropy in bits, using each object's type frequency. Eight red rings give zero bits. Two objects of each type give two bits.

![Object F1 by entropy and scene size, including a comparison of ordinary conditioning and joint guidance](complexity_entropy_views.png)

The lower-right panel compares two sampling methods. We also ran a separate check in [analyze.py](analyze.py) to see how much F1 depends on pairing an image with its own request.

For the 290 conditional ID outputs requested at N = 8, we scored each target against every output in that pool. The average over all pairings estimates the score for a random assignment. From the least to the most diverse group, this baseline rose from 0.22 to 0.53. The advantage of the correct pairing shrank from 0.55 to 0.21, mostly because the baseline rose. Raw F1 stayed between 0.74 and 0.79.

## Reproduce the results

**Check the numbers** with Python 3.10 or later from the repository root. This uses only the standard library and the saved detections in [evaluation.zip](evaluation.zip).

```bash
python analyze.py
```

Compare the output with [results.txt](results.txt). The archive also contains the generated images and the original evaluation tables.

**Rebuild the plots** on CPU. Keep [by_complexity.csv](by_complexity.csv) next to the notebook and run all cells.

```bash
python -m pip install numpy pandas matplotlib jupyterlab
python -m jupyter lab Accuracy_complexity_analysis.ipynb
```

**Train the model** in Google Colab with a GPU runtime. Open [ColorShapes_V4.ipynb](ColorShapes_V4.ipynb), put [ColorShapes_v2.zip](ColorShapes_v2.zip) in the root of My Drive or upload it when prompted, and run all cells. Choose a fresh RUN name for a new experiment. Use MODE = "probe" for a short test or MODE = "train" for the full run. Evaluation mode requires a compatible checkpoint. The repository includes saved outputs but no trained weights.

To regenerate the dataset, install the packages in [requirements.txt](requirements.txt) and run `python build.py` in a clean folder containing [build.py](build.py) and [dataset.py](dataset.py). The [dataset notes](DATASET.md) describe the splits and validation checks in Russian.

## Contributors

Kirill designed and generated the dataset. Maxim implemented and trained the model. We analyzed the results together.
