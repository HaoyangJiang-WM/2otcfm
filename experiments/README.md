# Experiment scope

This directory follows the experimental organization of the paper while
keeping the public release focused on VTV-FM itself.

## Included

| Directory | Purpose | Main entry points |
|---|---|---|
| `toy_2d/` | Missing-terminal-velocity experiments on the seven reported 2D datasets | `train.py`, `datasets.py` |
| `pde/` | Observed-terminal-velocity experiments for NS2D and KS2D fields | `train.py`, `evaluate.py` |
| `cifar10/` | Missing-terminal-velocity image generation, objective ablations, FID, and qualitative grids | `train.py`, `eval_fid.py`, `sample_grid.py` |

The shared closure, full and projected action costs, Hermite bridge, losses,
OT pairing, and numerical solvers live in `../vtvfm/` to avoid three diverging
copies of the method.

## Regularizers kept in the release

- `L_va`: local velocity-acceleration consistency (Eq. 10a).
- `L_xv`: local position-velocity-acceleration consistency (Eq. 10b).
- `L_ADM`: normalized acceleration-divergence matching (Eq. 11).

These are the regularizers used in the paper's main objective ablations. The
latent-terminal-velocity experiments use the normalized ADM target `-3`; the
observed-terminal-velocity PDE experiment uses `-4`.

## Deliberately excluded

The private research workspace also contains baseline implementations,
one-off plotting utilities, solver sweeps, intermediate v1-closure rules,
local-PCA pairing penalties, velocity-head variants, and early unnormalized
velocity-divergence experiments. They are not required to reproduce the core
VTV-FM method or its principal tables and are intentionally omitted from this
camera-ready repository.
