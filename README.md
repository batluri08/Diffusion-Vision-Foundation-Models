# Diffusion & Vision Foundation Models (PyTorch, CLIP, DINO)

Implementations of a text-conditioned denoising diffusion model (DDPM) built from scratch in PyTorch, plus downstream applications of two vision foundation models: CLIP (zero-shot classification and text-to-image retrieval) and DINO (video object segmentation from frozen self-supervised features).

## Highlights

**Denoising Diffusion (DDPM)** — [`DDPM.ipynb`](DDPM.ipynb)
- Forward and reverse diffusion processes implemented from the DDPM paper equations: `q_sample`, `p_sample`, noise/x₀ reparameterizations, and the weighted MSE training objective ([`xcs231n/gaussian_diffusion.py`](xcs231n/gaussian_diffusion.py))
- UNet denoiser with residual blocks, skip connections, and text conditioning ([`xcs231n/unet.py`](xcs231n/unet.py))
- Classifier-free guidance (`cfg_forward`), validated against reference outputs to relative error < 1e-6
- Trained for text-to-emoji generation using CLIP text embeddings as conditioning

**CLIP** — [`CLIP_DINO.ipynb`](CLIP_DINO.ipynb)
- Fully vectorized image–text cosine similarity
- Zero-shot image classification over arbitrary class taxonomies
- Batched text-to-image retrieval with precomputed image embeddings ([`xcs231n/clip_dino.py`](xcs231n/clip_dino.py))

**DINO** — [`CLIP_DINO.ipynb`](CLIP_DINO.ipynb)
- Video object segmentation on DAVIS-2017: a lightweight MLP head trained on frozen DINO ViT patch features from the first frame, then propagated across the video
- **0.623 mean IoU** across all frames (assignment target: > 0.55)
- Attention-map visualizations of what DINO's [CLS] token attends to

## Repository structure

```
DDPM.ipynb                    # Diffusion training + sampling walkthrough (with outputs)
CLIP_DINO.ipynb               # CLIP + DINO experiments (with outputs)
xcs231n/
  gaussian_diffusion.py       # DDPM forward/reverse processes, beta schedules, loss
  unet.py                     # UNet denoiser + classifier-free guidance
  clip_dino.py                # CLIP zero-shot / retrieval, DINO segmentation
  ddpm_trainer.py             # Training loop utilities
  emoji_dataset.py            # Emoji dataset loader
  datasets/get_datasets.sh    # Downloads training data (not committed)
```

## Setup

```bash
pip install torch torchvision numpy opencv-python tqdm pillow
pip install git+https://github.com/openai/CLIP.git
bash xcs231n/datasets/get_datasets.sh   # fetch emoji dataset + text embeddings
```

## Acknowledgments

Built as part of Stanford's XCS231N (Deep Learning for Computer Vision). Course scaffolding provides the notebook structure and utilities; the model implementations in the marked sections are my own.
