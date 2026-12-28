# EchoNet-Dynamic attribution evaluation

## Install

Use Python 3.10. From the repository root:

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests

For the recorded GPU configuration, install PyTorch 2.6.0 and torchvision 0.21.0 with CUDA 12.4 from the PyTorch wheel index. Use the same PyTorch version when comparing Grad-CAM maps because the hook retains torchvision's in-place residual behavior.

## Inputs

Obtain [EchoNet-Dynamic](https://echonet.github.io/dynamic/) under its Research Use Agreement. Pass its root containing the original FileList.csv, VolumeTracings.csv and Videos directory. Obtain the authorized fixed epoch-2 R(2+1)D-18 checkpoint independently. The supplied configuration verifies the three input hashes and loads the model state strictly. The dataset and checkpoint are separate inputs.

## Run

The commands below use shell variables for paths you supply. Each evaluation writes a local SQLite progress journal and exports CSV scores. Reuse the output directory to resume the same configuration. Use a separate directory for each mode.

    python -m echonet_eval.evaluate main --data "$DATA" --checkpoint "$WEIGHTS" --output runs/main --mask-tolerance
    python -m echonet_eval.evaluate ig --data "$DATA" --checkpoint "$WEIGHTS" --output runs/ig
    python -m echonet_eval.evaluate temporal --data "$DATA" --checkpoint "$WEIGHTS" --output runs/temporal
    python -m echonet_eval.evaluate weights --data "$DATA" --checkpoint "$WEIGHTS" --output runs/weights --device cpu
    python -m echonet_eval.statistics main --input runs/main --output runs/main-summary
    python -m echonet_eval.statistics ig --input runs/ig --output runs/ig-summary
    python -m echonet_eval.statistics temporal --input runs/temporal --output runs/temporal-summary
    python -m echonet_eval.statistics weights --input runs/weights --output runs/weights-summary

The main mode evaluates official validation and test clips with exact source-frame alignment, uniform support and translated-mask references. The tolerance option varies the final mask buffer while preserving the primary two-pixel setting. The IG mode pairs the first 50 eligible validation videos with the same Grad-CAM inputs and uses a zero baseline and 128 Gauss–Legendre steps. The optional ig-benchmark mode compares 32, 64 and 128 steps on six unperturbed clips. Temporal and parameter-randomization modes use fixed validation subsets. Evaluation recomputes maps locally, so fresh maps may differ numerically from archived outputs across devices or backends. Generated files are local and can contain protected video identifiers.
