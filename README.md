# Few-step image generation with flow matching and diffusion

[Gadisa Firisa](https://github.com/gadisa-firisa) and I worked on generating Simpsons faces with one, two or four network evaluations per image. We used the U-Net, data splits and evaluation scripts from the [KAIST Image Generation Challenge](https://github.com/KAIST-Visual-AI-Group/Diffusion-2025-Image_Challenge).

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

We use Fréchet Inception Distance (FID) to compare samples at each evaluation budget.

## Related work

- [Variance-preserving diffusion course project](https://github.com/EliasSf73/Variance-Preserving-Diffusion)
- [Diffusion and flow study notes](https://eliassf73.github.io/diffusion-and-flow-models/)
