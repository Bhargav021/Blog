---
title: Bimanual Robotic Manipulation with Vision-Language-Action Systems
tags:
  - projects
  - robotics
  - diffusion
  - vision-language-action
  - diffusion-models
  - multimodal
cssclasses:
  - story-page
---

<nav class="story-rail" aria-label="Project timeline"><ol>
<li data-stage="context"><a data-no-popover="true" href="#context">Context</a></li>
<li data-stage="synthetic-data-first"><a data-no-popover="true" href="#synthetic-data-first">Synthetic data first</a></li>
<li data-stage="dataset-conversion"><a data-no-popover="true" href="#dataset-conversion">Dataset conversion</a><ul><li>Corrupted archives</li></ul></li>
<li data-stage="action-heatmaps"><a data-no-popover="true" href="#action-heatmaps">Action heatmaps</a></li>
<li data-stage="controlnet-training"><a data-no-popover="true" href="#controlnet-training">ControlNet training</a></li>
<li data-stage="training-stability"><a data-no-popover="true" href="#training-stability">Training stability</a><ul><li>Early mixed precision</li></ul></li>
<li data-stage="conditioning-experiments"><a data-no-popover="true" href="#conditioning-experiments">Conditioning experiments</a><ul><li>Canny edge maps</li><li>UNet fine-tuning</li></ul></li>
<li data-stage="better-validation"><a data-no-popover="true" href="#better-validation">Better validation</a></li>
<li data-stage="impact-and-learning"><a data-no-popover="true" href="#impact-and-learning">Impact and learning</a></li>
</ol></nav>

- Tagline: Training diffusion models for dual-arm manipulation
- Category: Current Research
- GitHub: [spacefly](https://github.com/iamty8/spacefly)

## Context

Most VLA models are designed for single-arm manipulation. Bimanual tasks need dataset conversion and action representation that preserve dual-gripper coordination.

## Role

Research Engineer owning dataset conversion, action heatmap generation, ControlNet+GenIMA training, and Hugging Face dataset compatibility fixes.

## Synthetic data first

A generated dataset of about 100 samples came first: a workspace, one object and two grippers, seen from four cameras. The four views are tiled into one 2x2 image, paired with a text instruction and a target heatmap. This confirmed that the full training loop worked before any real data entered it.

## Dataset conversion

- Converted the PerAct2 bimanual dataset (700+ demonstrations) to the LLaVa prompt format.
- Checked real downloads for corrupted images, inconsistent folders and missing targets. Only part of one public dataset passed.
- Fixed iterable dataset compatibility issues so that large trajectory sets could be streamed during training.

## Action heatmaps

Each target encodes both grippers in one image, so the model learns the action as a picture:

- **Left gripper:** blue and cyan.
- **Right gripper:** orange and red.
- **State:** open and closed are drawn explicitly.
- **Position and orientation:** a Gaussian spot with colored direction lines.

## ControlNet training

ControlNet was trained with GenIMA on Stable Diffusion 1.5, conditioned on the camera image and the action. The base model stayed frozen at first, so only the new conditioning branch had to learn.

## Training stability

Early runs produced NaN losses. Training moved to full 32-bit precision with checks for invalid values, plus gradient clipping and a cosine schedule. Mixed precision returned later, once training was stable.

## Conditioning experiments

- **Canny edge maps** were tested as an alternative input to the camera image.
- **UNet fine-tuning** alongside ControlNet was tested after the frozen setup worked.

Neither was compared in a controlled study, so no gain is claimed for them.

## Better validation

- Corrected an early validation loss that had been computed incorrectly.
- Added configurable guidance scales, trajectory-level logging and image output during validation.
- Added resumable training runs.

## Impact and learning

- Successfully trained with dual-gripper action conditioning at scale
- Learned to bridge robotics action-vector datasets with modern prompt-driven VLA pipelines
