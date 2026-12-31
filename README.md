# Few-step image generation with flow matching and diffusion

A collaborative KAIST course project by Elias Firisa and Gadisa Firisa, investigating generative modeling of Simpsons face images under a small number of function evaluations (NFE).

The project extends the [KAIST Diffusion 2025 Image Challenge](https://github.com/KAIST-Visual-AI-Group/Diffusion-2025-Image_Challenge) course scaffold. The supplied U-Net backbone, dataset splits and evaluation pipeline are distinct from our model and training modifications.

## Implementation

- Flow matching: scheduler, velocity prediction and sampling.
- EDM/variance-exploding diffusion: network preconditioning and noise scheduling.
- Consistency training: an experimental alternative with EMA teacher updates.
- Configurable training loop, automatic mixed precision on CUDA, checkpoints and loss curves.

| File | Purpose |
| --- | --- |
| [custom_model.py](custom_model.py) | Method selection and model construction |
| [src/algorithms/](src/algorithms/) | Modular generative algorithms |
| [train.py](train.py) | Training and checkpointing |
| [train_flow.sh](train_flow.sh) | Flow matching experiment launcher |
| [dataset.py](dataset.py) | Simpsons data loading |
| [sampling.py](sampling.py) | Sampling |
| [measure_fid.py](measure_fid.py) | FID evaluation |

## Getting started

```bash
git clone https://github.com/EliasSf73/Flow-Based-Generative-Model-Simpsons-Dataset.git
cd Flow-Based-Generative-Model-Simpsons-Dataset
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --help
bash train_flow.sh
```

Use a CUDA-capable environment for the full training run. The convenience launcher uses 100,000 iterations, batch size 48, learning rate 2e-5 and time weighting; it uses tmux if installed, otherwise it runs directly. Adjust the parameters for your hardware.

The original course evaluation compares FID at NFE 1, 2 and 4. This README does not claim a benchmark result; record the checkpoint, sampling configuration and FID when reproducing a run. The code has not been independently rerun for this documentation update.

## Related work

- [Variance-preserving diffusion course project](https://github.com/EliasSf73/Variance-Preserving-Diffusion)
- [Diffusion and flow study notes](https://eliassf73.github.io/diffusion-and-flow-models/)
