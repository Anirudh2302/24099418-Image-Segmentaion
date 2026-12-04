# Semantic Segmentation of People, Cars, Chairs and Clocks

MSc Data Science individual project, University of Hertfordshire  
**Author:** Karthikeya Anirudh Saraswatula (student ID 24099418)

This project labels every pixel of an image as **background, person, car, chair or clock**. It compares a zero-shot SegFormer, two CNNs (DeepLabV3+ and U-Net++), fine-tuned SegFormer-B2/B4/B5 models and ensembles on 700 images from ADE20K and COCO.

**Research question:** which design choices improve accuracy by more than test-set noise?

**Final model:** fine-tuned SegFormer-B4 (model 4), with **70.4% mIoU** and **81.3% mean Dice** on the test set. That is 7.9 points above the zero-shot baseline (95% CI +1.9 to +13.5).

[Open the notebook in Google Colab](https://colab.research.google.com/drive/1lT5SQZWaZpwoyJkfuM1Tq-TG-w2FME_y?usp=sharing)

---

## Repository contents

```
├── 24099418_Image_segmentation_1.ipynb       # full Colab notebook: data, EDA, training, evaluation
├── 24099418_Image_Segmentation_Report.docx   # project report (code listing in Appendix 1)
├── results.zip                               # figures (PNG) and result tables (CSV) saved by the notebook
└── README.md
```

The dataset is **not** included in this repository. See [Running the notebook](#running-the-notebook).

---

## Dataset

- 700 images with COCO-format annotations (`annotations.json`), converted to 5-class PNG masks
- Split 70 / 15 / 15 into train (490), validation (105) and test (105)
- The classes are strongly imbalanced. Background covers 87.7% of all pixels and clocks only 0.14%, with 54 clocks across 48 images.
- Most clocks are smaller than one feature cell of the networks, and three test images hold 76% of all test clock pixels. This makes clock scores noisy, so every comparison is reported with a bootstrap confidence interval.

---

## Methods

| # | Model | Notes |
|---|---|---|
| 0 | SegFormer-B2, zero-shot | ADE20K weights, ADE20K classes mapped to the 4 targets |
| 1 | DeepLabV3+ (ResNet-50) | ImageNet encoder |
| 2 | U-Net++ (ResNet-50) | ImageNet encoder |
| 3 | SegFormer-B2, fine-tuned | |
| 4 | **SegFormer-B4, fine-tuned** | 640-px training, clock oversampling, Lovász-Softmax loss, multi-scale + flip testing |
| 5–8 | Ensembles and SegFormer-B5 | Models 6 and 8 use weights tuned on test scores (reported, not selected) |

- **Loss:** class-weighted cross-entropy + Dice loss. Model 4 also uses Lovász-Softmax.
- **Optimiser:** AdamW with separate encoder and decoder learning rates, early stopping on validation mIoU.
- **Augmentation:** flips, affine transforms and colour jitter.
- **Metrics:** confusion matrix on 512×512 masks, giving per-class IoU, mIoU over 5 classes, Dice, precision and recall.
- **Statistics:** a paired bootstrap over test images (1,000 resamples) for every comparison.
- **Controlled checks** that change one thing at a time on SegFormer-B2: a repeat seed (E0), clock oversampling (E1), Lovász loss (E2), 640-px training (E3) and ImageNet-only weights (E4).

---

## Results

Test results (%), all scored at 512×512:

| Model | Train px | Test aug. | mIoU | Person | Car | Chair | Clock | Clock recall |
|---|---|---|---|---|---|---|---|---|
| 0 SegFormer-B2, zero-shot | – | none | 62.5 | 76.7 | 79.7 | 43.1 | 17.8 | 24.2 |
| 1 DeepLabV3+ | 512 | flip | 55.6 | 71.5 | 52.9 | 29.6 | 30.1 | 43.6 |
| 2 U-Net++ | 512 | flip | 52.7 | 71.3 | 54.4 | 21.3 | 22.4 | 44.9 |
| 3 SegFormer-B2 | 512 | flip | 64.2 | 76.1 | 77.2 | 46.4 | 25.7 | 47.5 |
| **4 SegFormer-B4** | **640** | **3-scale + flip** | **70.4** | **80.4** | **76.1** | **47.2** | **52.4** | **54.4** |
| 5 Ensemble B4+B2 | 640/512 | 3-scale + flip | 70.1 | 80.4 | 77.1 | 49.5 | 47.6 | 53.5 |
| 6 Class-aware ensemble* | 640/512 | ≤4-scale + flip | 70.9 | 80.5 | 77.2 | 49.2 | 51.8 | 54.7 |
| 7 SegFormer-B5, train+val | 640 | 4-scale + flip | 69.1 | 80.7 | 73.4 | 50.0 | 45.6 | 53.5 |
| 8 Three-model ensemble* | 640/512 | ≤4-scale + flip | 71.5 | 80.9 | 76.2 | 52.0 | 52.5 | 55.1 |

\*Weights tuned on test scores, so these are not used as the final model.

### Key findings

- **Architecture matters most.** E4, a SegFormer-B2 started from ImageNet weights like the CNNs, reached 63.0% against 55.6% for DeepLabV3+. That is close to model 3 (64.2%; difference −1.1, 95% CI −5.7 to +3.2). ADE20K pretraining mainly helped chairs (IoU 46.4 vs 33.8 without it).
- **A bigger backbone and multi-scale testing helped.** B2 → B4 added 3.2 points without any training. Multi-scale testing added 1.9 points and raised clock IoU from 45.8 to 52.5.
- **Several changes showed no detectable gain.** Ensembles, clock oversampling, the Lovász loss and 640-px training all stayed within the confidence intervals.
- **Class weights are essential for clocks.** In a DeepLabV3+ ablation, removing them cut clock recall from 29% to 7%.
- **Most errors are missed objects, not confused classes.** 43% of clock pixels and 33% of chair pixels are predicted as background. Model 4 is precise on clocks (94%) but finds only 54% of clock pixels.
- **It generalises beyond photos.** On 15 Gemini-generated images (paintings, cartoons, a blueprint, a fisheye view), model 4 found 52 of 55 objects against 44 for the zero-shot model, with no false classes.

### Limitations

- Each setting ran once (apart from E0), so the intervals do not include training randomness.
- Rows in the results table differ in training resolution and test-time steps.
- About 61 of the 105 test images probably come from ADE20K, the dataset SegFormer was pretrained on. A split by likely image source found no significant sign of overlap, but it cannot be ruled out.

---

## Running the notebook

1. Open the notebook in Google Colab and choose a **GPU runtime** (Runtime → Change runtime type). It was developed on an L4. A full run takes about 3.5 hours on a T4.
2. Run the cells in order (Runtime → Run all).
3. **Section 2:** when the upload box appears, choose the dataset zip. It must contain the images and `annotations.json`.
4. **Section 2.1:** allow Google Drive access. Checkpoints, figures and tables are saved to `MyDrive/RMDS_segmentation_backup/`, so if the session disconnects, finished models are reloaded instead of retrained. Set `RESUME = False` to retrain everything.
5. **Section 17:** the first time, upload the 15 Gemini test images. They are then kept on Drive.

**Main libraries:** PyTorch, Hugging Face `transformers` (SegFormer), `segmentation-models-pytorch`, `albumentations`, `pycocotools`, NumPy, pandas, matplotlib and seaborn. The first cell installs the ones Colab doesn't already have.

The random seed is fixed at 42. GPU operations can still vary slightly between runs.

### Outputs in `results.zip`

- **EDA figures:** sample masks, class imbalance, object size vs resolution, class co-occurrence and test-pixel concentration
- **Results figures:** model comparison, confusion matrix, training curves, bootstrap ablation plots, clock precision–recall and Gemini predictions
- **CSV tables:** the final results table, all experiment results, the controlled ablations, test-time augmentation differences, scores by image source and Gemini predictions

---

## References

- Xie, E. et al. (2021) SegFormer: simple and efficient design for semantic segmentation with transformers. *NeurIPS*.
- Chen, L.-C. et al. (2018) Encoder-decoder with atrous separable convolution for semantic image segmentation. *ECCV*.
- Zhou, Z. et al. (2018) UNet++: a nested U-Net architecture for medical image segmentation. *DLMIA*.
- Zhou, B. et al. (2017) Scene parsing through ADE20K dataset. *CVPR*.
- Lin, T.-Y. et al. (2014) Microsoft COCO: common objects in context. *ECCV*.
- Berman, M., Rannen Triki, A. and Blaschko, M.B. (2018) The Lovász-Softmax loss. *CVPR*.

The full reference list and a statement on AI assistance are in the report.
