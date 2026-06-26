# Multimodal Generation with CLIP

Text-to-image generation using **VQGAN + CLIP**. Given a natural-language prompt, this notebook synthesizes a matching image by optimizing the latent code of a pretrained VQGAN generator so that its output is maximally aligned — as measured by CLIP — with the target text. It also supports negative prompts and can interpolate between multiple prompts to render a smooth animated video.

## How It Works

The pipeline couples two pretrained models with no additional training of either:

1. **VQGAN** (`vqgan_imagenet_f16_16384` from [taming-transformers](https://github.com/CompVis/taming-transformers)) acts as the image generator. Instead of training the network, a latent tensor is treated as the only learnable parameter and is optimized directly.
2. **CLIP** (`ViT-B/32` from [OpenAI CLIP](https://github.com/openai/CLIP)) acts as the guidance signal. It encodes both the generated image and the text prompt into a shared embedding space.

On each iteration the latent is decoded into an image, augmented into a batch of random crops (random affine transforms, flips, and additive noise to improve robustness), and scored against the prompt embeddings. The loss is the cosine similarity between image and text embeddings:

- **Include prompts** are *maximized* (pull the image toward the desired content).
- **Exclude prompts** are *minimized* (push the image away from unwanted features, e.g. `watermark`).

Gradients flow back to the latent tensor via AdamW, gradually steering the generated image toward the prompt.

## Features

- **Prompt-driven synthesis** — generate images from arbitrary text descriptions.
- **Negative prompting** — suppress unwanted attributes with exclude prompts and a tunable penalty weight.
- **Crop-based augmentation** — 32 random crops per step (affine + flip + noise) for sharper, more coherent results.
- **Latent interpolation** — smoothly morph between the latents of several prompts and export the sequence as an MP4 video.
- **Self-contained notebook** — clones dependencies, downloads model checkpoints, and runs end to end.

## Requirements

- Python 3.x
- A **CUDA-enabled GPU** (the notebook calls `.cuda()` throughout; Google Colab with a GPU runtime works well)
- Key libraries: `torch`, `torchvision`, `CLIP`, `taming-transformers`, `omegaconf==2.0.0`, `pytorch-lightning==1.0.8`, `einops`, `ftfy`, `regex`, `imageio`, `PIL`, `matplotlib`

## Usage

1. Open `Multimodal_Generation_with_CLIP.ipynb` (Google Colab recommended; select a GPU runtime).
2. Run the setup cells in order — they clone CLIP and taming-transformers, install dependencies, and download the VQGAN ImageNet checkpoint.
3. Set your prompts:

   ```python
   include = ['A painting of a pineapple in a bowl']
   exclude = 'watermark'
   extras  = ''
   total_iter = 110
   show_step  = 10   # preview the result every 10 iterations (after iteration 80)
   ```

4. Run the training loop to generate the image. Intermediate results are displayed as optimization progresses.
5. (Optional) Provide several include prompts and run the interpolation + video cells to render a morphing animation saved as `video.mp4`.

## Key Parameters

| Parameter | Description |
|-----------|-------------|
| `learning_rate` | Step size for optimizing the latent (default `0.5`) |
| `total_iter` | Number of optimization steps per prompt |
| `noise_factor` | Strength of noise added to crops (default `0.22`) |
| `im_shape` | Output image dimensions (default `450×450×3`) |
| `alpha` / `beta` | Weights for the include (maximize) and exclude (minimize) loss terms |
| `num_crops` | Random crops sampled per step (default `32`) |

## Notes

- Results are stochastic — the latent is randomly initialized, so re-running yields different images.
- The VQGAN checkpoint is downloaded from the Heidelberg University file server; if a link is down, substitute another `vqgan_imagenet_f16_16384` checkpoint.
- This is an exploration of the VQGAN+CLIP guided-synthesis technique rather than a packaged application.

## Acknowledgements

- [OpenAI CLIP](https://github.com/openai/CLIP)
- [Taming Transformers (VQGAN)](https://github.com/CompVis/taming-transformers)
