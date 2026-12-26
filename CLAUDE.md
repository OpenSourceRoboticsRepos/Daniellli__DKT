# CLAUDE.md

DKT estimates depth (and normals) of transparent and reflective objects in video.
It is a Wan2.1 video diffusion transformer with LoRA weights: the RGB latents are
concatenated with noise and denoised into a disparity video (ICRA 2026,
arXiv 2512.23705). The repository holds inference only: no training code, no
evaluation code, no reference numbers.

## Run (upstream)

- `python demo.py`: `examples/1.mp4` (Git LFS) to `logs/demo.mp4`. `python app.py`: Gradio.
- The first run downloads about 24 GB for the 1.3B model: DiT 3.1, LoRA 2.8, umT5 11.4,
  VAE 0.5, CLIP 4.8, MoGe-2 1.3.

## Architecture

- `dkt/pipelines/pipelines.py`: `DKTPipeline` (resize to 832x480, 5 steps, windows of
  21 latent frames with overlap 3, seed 1) on top of `WanVideoPipeline` (DiffSynth-Studio).
  `depth_map` is an 8-bit **disparity** in 0-1, up to a scale and shift.
- `tools/eval_utils.py`: `transfer_pred_disp2depth` fits scale and shift to a reference
  depth and inverts. `prediction2pc*` uses MoGe-2 for scale and intrinsics.
- `dkt/models`, `dkt/schedulers`, `dkt/vram_management`: Wan2.1 modules.

## Docker

- `Dockerfile`: Python 3.10, torch 2.6 (CUDA 11.8), MoGe pinned to its MoGe-2 state.
- `docker/fetch_data.sh <data>`: weights and 24 TransPhy3D sequences.
- `docker/run_demo.py`: inference with the authors' `__call__`, metrics (written for the
  demo), comparison with Table I. `LIMIT=1` for a quick test, `REUSE=1` to resume.
- `docker/prompt_embedding.safetensors`: umT5 embeddings of the two fixed prompts
  ("depth" and empty), made by `docker/make_prompt_embedding.py`; replaces 11 GB.
- A CUDA GPU is needed; there is no practical CPU path.
