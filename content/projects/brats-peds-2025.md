---
title: "BraTS-PEDs 2025: Pediatric Brain Tumor Segmentation"
description: "How a 3D segmentation model for pediatric brain tumors was built, what each experiment showed, and why naming the tissue is harder than finding the tumor."
date: 2026-12-29
aliases:
  - projects/brats-peds-2024
  - experience/brats-peds-research-assistant
  - blog/brats-peds-learning-notes
cssclasses:
  - story-page
tags:
  - projects
  - research
  - medical-ai
  - medical-imaging
  - 3d-segmentation
  - pytorch
  - machine-learning
  - model-evaluation
---

<nav class="story-rail" aria-label="Project timeline"><ol>
<li data-stage="clinical-motivation"><a data-no-popover="true" href="#clinical-motivation">Clinical motivation</a></li>
<li data-stage="current-status"><a data-no-popover="true" href="#current-status">Current status</a></li>
<li data-stage="from-25d-to-3d"><a data-no-popover="true" href="#from-25d-to-3d">From 2.5D to 3D</a><ul><li>2.5D UNet++</li><li>Windowed Swin</li></ul></li>
<li data-stage="adding-complexity"><a data-no-popover="true" href="#adding-complexity">Adding complexity</a><ul><li>Prototype learning</li><li>Six region heads</li><li>Dual-head model</li></ul></li>
<li data-stage="rethinking-the-scans"><a data-no-popover="true" href="#rethinking-the-scans">Rethinking the scans</a><ul><li>N4 and Nyul</li><li>CLAHE</li></ul></li>
<li data-stage="a-simpler-stronger-base"><a data-no-popover="true" href="#a-simpler-stronger-base">A simpler base</a></li>
<li data-stage="results"><a data-no-popover="true" href="#results">Results</a></li>
<li data-stage="where-the-score-is-lost"><a data-no-popover="true" href="#where-the-score-is-lost">Where the score is lost</a></li>
<li data-stage="teaching-tissue-names"><a data-no-popover="true" href="#teaching-tissue-names">Teaching tissue names</a><ul><li>Harder sampling</li><li>Absent-tissue loss</li><li>Presence head</li><li>Naming loss</li><li>Cyst transplant</li><li>Relative inputs</li></ul></li>
<li data-stage="lessons-and-next-question"><a data-no-popover="true" href="#lessons-and-next-question">Lessons and next question</a></li>
</ol></nav>

**Research Assistant** · Los Angeles, CA · Jul 2025 to present · [Code on GitHub](https://github.com/Bhargav021/BraTs-Challenge-6)

Locating the tumor proved to be the easier half of the problem. The model outlines the whole tumor well in most patients. Separating cyst from edema inside that outline is where accuracy falls, and the experiments below explain why.

## Clinical motivation

Tumor outlines on MRI support diagnosis, treatment planning and the tracking of treatment response. Drawing one by hand means marking a 3D volume slice by slice, so an accurate automatic outline would save expert time and make measurements easier to compare between visits.

Pediatric tumors are a separate problem from adult ones. Most cases in this dataset are diffuse midline gliomas, which grow in different places and contain a different mix of tissue than adult glioblastoma. The [BraTS-PEDs dataset](https://doi.org/10.7937/dx5c-tj86) labels four tissues:

- **Enhancing tumor:** takes up contrast agent.
- **Non-enhancing tumor:** abnormal, without contrast uptake. It fills 73% of the tumor volume in the training split.
- **Cyst:** fluid inside the tumor. It fills 5%.
- **Edema:** swelling around the tumor. It fills 11%.

Tumor core is the first three together. Whole tumor is all four.

> [!note] Research only
> This is a research model. It is not a clinical tool, and no result here has been tested in clinical use.

## Current status

<div class="stat-row"><div><strong data-count>0.884</strong><span>mean Dice, whole tumor</span></div><div><strong data-count>0.861</strong><span>mean Dice, tumor core</span></div><div><strong data-count>259</strong><span>patients, each scored by a model that never saw that patient</span></div><div><strong data-count>1,408</strong><span>MRI volumes prepared, from 352 patients</span></div></div>

Dice measures overlap with the expert outline: 1 is a perfect match, 0 is none.

- **Works:** the whole-tumor and tumor-core outlines.
- **Partly works:** enhancing tumor, at 0.535.
- **Open:** cyst (0.225) and edema (0.161). Published models trained on the same dataset score about the same on both.

Each experiment below follows the same card: what was tried, why, how, the result, and why it failed. Causes are marked **measured** or **likely**.

## From 2.5D to 3D

The first models read three neighboring slices at a time. This 2.5D setup fits on a small GPU and gives the network a hint of depth.

<details class="exp"><summary>2.5D UNet++ <em>Replaced</em></summary><dl><dt>Tried</dt><dd>A UNet++ that segments one slice from a stack of three.</dd><dt>Why</dt><dd>Low memory use, and a quick way to test the full training loop.</dd><dt>How</dt><dd>Dense skip connections, attention gates, and an asymmetric focal Tversky loss that penalizes missed tumor more than false tumor.</dd><dt>Result</dt><dd>A working pipeline. Small tissues stayed unreliable, and single-slice false spots appeared.</dd><dt>Why it failed</dt><dd><strong>Likely:</strong> three slices carry too little depth to tell tissues apart when both look alike in one slice.</dd></dl></details>
<details class="exp"><summary>Windowed Swin attention <em>Dropped</em></summary><dl><dt>Tried</dt><dd>Swin Transformer blocks inside the decoder.</dd><dt>Why</dt><dd>Attention can relate distant parts of a slice, which convolutions see only late in the network.</dd><dt>How</dt><dd>Attention over the full slice first, then over 8 x 8 windows after the first version ran out of memory.</dd><dt>Result</dt><dd>It trained, but was never compared against the same model without attention.</dd><dt>Why it failed</dt><dd><strong>Likely:</strong> attention within a slice does not supply the missing depth. Published results on this dataset later showed that three network sizes of the same family differ by at most 0.016 in mean Dice.</dd></dl></details>

Every revision kept the same limit of three slices, so the next version read full 3D patches.

## Adding complexity

The 3D model gained a new component for every weakness: mining of difficult patches, learned tissue prototypes, separate outputs per region.

<details class="exp"><summary>Hard negative mining and prototype learning <em>Dropped</em></summary><dl><dt>Tried</dt><dd>Replaying patches the model got wrong, and pulling voxels of the same tissue together in feature space.</dd><dt>Why</dt><dd>Cyst and enhancing tumor are rare, so ordinary training sees few examples.</dd><dt>How</dt><dd>A class-aware patch pool, a memory bank of tissue prototypes, and a supervised contrastive loss.</dd><dt>Result</dt><dd>No gain could be credited to any one part.</dd><dt>Why it failed</dt><dd><strong>Not isolated:</strong> many parts changed at once, so no comparison could show the effect of one.</dd></dl></details>
<details class="exp"><summary>Six region heads <em>Replaced</em></summary><dl><dt>Tried</dt><dd>One yes-or-no output for each of six tumor regions.</dd><dt>Why</dt><dd>The challenge scores regions, so training on regions seemed direct.</dd><dt>How</dt><dd>Six sigmoid outputs sharing one set of 24 features.</dd><dt>Result</dt><dd>The whole-tumor output learned well. The tissue outputs did not separate.</dd><dt>Why it failed</dt><dd><strong>Likely:</strong> whole tumor is the largest and easiest target, so it dominated the shared features.</dd></dl></details>
<details class="exp"><summary>Dual-head model <em>Replaced</em></summary><dl><dt>Tried</dt><dd>One head for the outline and one for the tissue.</dd><dt>Why</dt><dd>To stop the easy outline task from crowding out the tissue task.</dd><dt>How</dt><dd>A sigmoid outline head beside a five-class softmax head with a refinement block.</dd><dt>Result</dt><dd>An early checkpoint predicted no enhancing tumor, cyst or edema in any of 39 validation patients. A longer run diverged.</dd><dt>Why it failed</dt><dd><strong>Measured:</strong> the residual path had no normalization. Activations reached 41,985, and 16-bit training overflows at 65,504. By epoch 20, 145 of 440 training steps had to be skipped.</dd></dl></details>

Tissue scores from this period used an incorrect label order and are left out of this page. Whole-tumor results were not affected.

## Rethinking the scans

MRI brightness has no fixed unit. The same tissue can read 300 on one scanner and 1,200 on another, so preprocessing decides which contrast the network gets to see.

The first pipeline combined N4 bias correction, Nyul standardization, slice-by-slice CLAHE and an extra edge channel. **N4** and **Nyul** were removed for two reasons: one step could not be reproduced exactly, and the Nyul scale had been fitted on one MRI sequence and then applied to all four. Both were ruled out on those grounds and on published evidence, without a head-to-head test.

**CLAHE** was tested directly. It makes a scan look crisper to the eye, but the edema signal is a gentle brightness difference, and CLAHE flattens it.

<figure class="viz" data-viz="slider"><figcaption>Drag across the slice to compare. CLAHE lowered the separation between edema and nearby tissue in 43 of 45 patients: the median fell from 0.926 to 0.909, where 1 is perfect separation and 0.5 is chance. The patient shown is close to that median change.</figcaption></figure>

The final pipeline is short:

1. **Find the head.** An automatic threshold on each MRI sequence, merged into one mask with holes filled.
2. **Normalize inside the mask.** Each scan is z-scored on its own head voxels, so background noise cannot shift the scale.
3. **Fill the background with the scan's own air value.** Zero is the usual fill, but after z-scoring zero means average tissue. That created a false edge of 1.2 to 2.1 standard deviations around the head. Using the air value removed it.

All 261 labeled training scans convert back to the original geometry with every label voxel intact.

## A simpler, stronger base

The next version kept only components with evidence behind them: a plain 3D U-Net trained with the [nnU-Net](https://arxiv.org/abs/1809.10486) recipe.

```mermaid
flowchart LR
  A["Four MRI scans<br/>masked z-score"] --> B["6-stage<br/>3D U-Net"]
  B --> C["Tissue label<br/>per voxel"]
  C --> D["Cleanup and<br/>scoring"]
```

- **Architecture:** six stages, normalization after every convolution, and extra training outputs at lower resolutions.
- **Sampling:** half of the patches are centered on a tumor tissue, chosen evenly among the tissues present.
- **Faster training:** preparing one patch took 678 ms, and the GPU sat idle for 59% of each epoch. Storing tumor locations once per patient and moving augmentation to the GPU cut this to 108 ms.
- **Cleanup:** small fragments take the label of the tumor tissue they touch. False non-enhancing detections fell from 54 to 1 on 39 validation patients. The gain held in all five cross-validation folds.

This model trains stably and learns all four tissues.

## Results

Five models were trained, each tested on the fifth of patients left out of training. Every one of the 259 patients is therefore scored by a model that never saw that patient.

<figure class="viz" data-viz="regions"><figcaption>One dot per patient. The block under each axis holds patients who scored exactly 0: the tissue was missed, or was predicted where none exists. Patients with no such tissue and no prediction are not scored.</figcaption></figure>

| Region | Mean Dice | Median Dice | Published mean |
| --- | --- | --- | --- |
| Whole tumor | 0.884 | 0.925 | 0.86 |
| Tumor core | 0.861 | 0.918 | 0.85 |
| Non-enhancing | 0.787 | 0.876 | 0.77 to 0.80 |
| Enhancing | 0.535 | 0.690 | 0.53 to 0.55 |
| Cyst | 0.225 | 0.000 | 0.21 to 0.22 |
| Edema | 0.161 | 0.000 | 0.15 to 0.18 |

Published values are cross-validation results on the same dataset, from the [DKFZ nnU-Net model card](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-ped) and [Rai et al. 2026](https://www.alphaxiv.org/abs/10.64898/2026.11.11.765920). Patient counts and metric details differ slightly, so the comparison is approximate. None of these are leaderboard scores.

The median of zero for cyst and edema has two sources. Some patients have a cyst that the model misses. Others have none, and the model predicts one: 43 of 152 cyst-free patients received a false cyst.

<figure class="viz" data-viz="viewer"><figcaption>Three patients on FLAIR MRI. Move the slider through the slices and switch between the expert and model outlines. The strong case has the highest average Dice among patients with a clear amount of all three core tissues. The typical case sits near the median patient. In the failed case the outline scores 0.97, yet a large cyst is labeled as non-enhancing tumor. Images: BraTS-PEDs, The Cancer Imaging Archive, <a href="https://doi.org/10.7937/dx5c-tj86">doi:10.7937/dx5c-tj86</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, cropped, with outlines added.</figcaption></figure>

## Where the score is lost

The failed case above suggests a pattern. An error budget tests it on every patient: correct one kind of mistake using the expert labels, then measure how much the score improves.

<figure class="viz" data-viz="budget"><figcaption>Rare-tissue score is the average of detection, overlap and surface agreement for enhancing tumor, cyst and edema.</figcaption></figure>

- **Perfect outline, model's tissue names:** +0.011 (95% interval 0.002 to 0.021).
- **Perfect tissue names, model's outline:** +0.299 (95% interval 0.268 to 0.330).

The model finds the tumor and then misnames what is inside. On validation patients, 54% of true cyst voxels were labeled non-enhancing tumor and only 32% were labeled cyst.

The network can tell the tissues apart on patients it trained on. Separation of cyst from non-enhancing tumor is 0.981 there and 0.859 on new patients. The difficulty is carrying that knowledge to a new patient.

## Teaching tissue names

Six ideas targeted naming. The test rules for each were fixed before any result, so an outcome could not be reinterpreted afterwards. None of the six passed.

<figure class="viz" data-viz="experiments"><figcaption>Measured on 39 validation patients. A line that crosses zero means no clear effect. The two panels use different scores and cannot be compared with each other.</figcaption></figure>

<details class="exp" id="exp-hard-sampling"><summary>Harder sampling <em>No gain</em></summary><dl><dt>Tried</dt><dd>Showing more patches where the model invents rare tissue.</dd><dt>Why</dt><dd>False cysts were a frequent error.</dd><dt>How</dt><dd>Patches drawn from the model's own past mistakes, in a controlled 12-epoch fine-tune.</dd><dt>Result</dt><dd>Six-region score changed by -0.008 (interval -0.025 to 0.009).</dd><dt>Why it failed</dt><dd><strong>Likely:</strong> the network already separates tissues on training patients. More of the same patients adds nothing new.</dd></dl></details>
<details class="exp" id="exp-absent-loss"><summary>Absent-tissue loss <em>No gain</em></summary><dl><dt>Tried</dt><dd>A penalty for predicting tissue that a patient does not have.</dd><dt>Why</dt><dd>The standard loss gives almost no signal when a tissue is absent.</dd><dt>How</dt><dd>The Dice loss extended to absent tissues.</dd><dt>Result</dt><dd>Six-region score changed by -0.002 (interval -0.018 to 0.014).</dd><dt>Why it failed</dt><dd><strong>Likely:</strong> false cysts are confident naming errors inside the tumor, and the penalty does not teach the difference between the tissues.</dd></dl></details>
<details class="exp" id="exp-presence-head"><summary>Presence head <em>No gain</em></summary><dl><dt>Tried</dt><dd>A separate output that decides whether a tissue exists at all.</dd><dt>Why</dt><dd>A correct yes-or-no answer per patient would remove many false alarms.</dd><dt>How</dt><dd>A small classifier on the deepest features of the network.</dd><dt>Result</dt><dd>Six-region score changed by -0.010 (interval -0.027 to 0.007).</dd><dt>Why it failed</dt><dd><strong>Measured:</strong> the deepest features barely encode presence (0.589, where 0.5 is chance). The predicted tissue volume alone is a better guide (0.866).</dd></dl></details>
<details class="exp" id="exp-naming-loss"><summary>Naming loss <em>Worse</em></summary><dl><dt>Tried</dt><dd>Giving every tissue equal weight inside the tumor.</dd><dt>Why</dt><dd>Non-enhancing tumor fills most of the volume and dominates the ordinary loss.</dd><dt>How</dt><dd>An added loss, balanced per patient and per tissue.</dd><dt>Result</dt><dd>Cyst recall rose from 0.29 to 0.45, but the rare-tissue score fell by 0.051 (interval 0.004 to 0.097).</dd><dt>Why it failed</dt><dd><strong>Likely:</strong> equal weights teach the model that rare tissues are common. Predicted cyst volume reached 1.63 times the true volume.</dd></dl></details>
<details class="exp" id="exp-transplant"><summary>Naming loss and cyst transplant <em>Worse</em></summary><dl><dt>Tried</dt><dd>Copying real cysts from one patient into the scans of another, on top of the naming loss.</dd><dt>Why</dt><dd>Cyst volume is concentrated in few patients: 75 patients carry the statistical weight of about 16.</dd><dt>How</dt><dd>A bank of cysts taken from training patients only, inserted during training.</dd><dt>Result</dt><dd>Cyst recall reached 0.49. The rare-tissue score fell by 0.061 (interval 0.013 to 0.110), with false cysts in 11 more patients.</dd><dt>Why it failed</dt><dd><strong>Likely:</strong> transplants made cysts look even more common. Predicted cyst volume reached 2.07 times the true volume.</dd></dl></details>
<details class="exp" id="exp-relative-inputs"><summary>Tumor-relative inputs <em>No gain</em></summary><dl><dt>Tried</dt><dd>Describing each voxel relative to the rest of the same tumor.</dd><dt>Why</dt><dd>Brightness varies between patients, while contrast within one tumor should be more stable.</dd><dt>How</dt><dd>A second-stage classifier on the network output, the raw scan and the relative values, tested on all 259 patients.</dd><dt>Result</dt><dd>Relative values help when added to the raw scan (+0.035 separation) and add almost nothing on top of the network (+0.004). Relabeling the tumor this way changed the rare-tissue score by -0.006 (interval -0.015 to 0.002).</dd><dt>Why it failed</dt><dd><strong>Measured:</strong> the network had already learned this contrast.</dd></dl></details>

## Lessons and next question

- **Measure where the error is before adding a component.** The error budget ended work on outlines, where at most 0.011 was left to gain.
- **A sharper image can carry less information.** CLAHE looked better and separated edema worse.
- **Higher recall is easy to buy with false alarms.** Every idea that found more cysts also invented more.

The model recognizes rare tissues in familiar patients and hesitates on new ones. That points to one question: is the number of patients the limit? A study that trains on half of the patients is designed and has not started. If accuracy drops clearly with fewer patients, more data is the way forward. If accuracy barely moves, the answer lies in how the model learns.
