# FRMM Python Recreation

This repository now includes a Python implementation of the FRMM workflow that was originally demonstrated in MATLAB.

## What it does
1. Simulates the Lorenz system to obtain trajectories.
2. Builds a diffusion map embedding using the provided `diffusionKernel` translation.
3. Reconstructs the phase space via Takens delay embedding.
4. Trains a kernel ridge regressor to forecast the reconstructed attractor coordinate.
5. Reports error/correlation metrics and reproduces the main plots from the MATLAB script.

## Requirements
Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Usage
Run the end-to-end pipeline:

```bash
python frmm_pipeline.py
```

The script prints RMSE metrics and opens the three plots (diffusion embedding, reconstructed attractor, prediction vs. ground truth).

## Customization
Edit the `FRMMConfig` dataclass in `frmm_pipeline.py` to adjust hyperparameters such as the diffusion kernel bandwidth, embedding dimensions, and simulation horizon.
