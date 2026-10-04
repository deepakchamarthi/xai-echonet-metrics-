# Fixed-predictor EchoNet Grad-CAM analysis

This directory contains the executed analysis scripts and archived configuration for `q3q4_reconstruction_v1`, together with a checkpoint verification utility. The fixed predictor is a one-channel R(2+1)D-18 EF regressor with a 512-to-256-to-1 head. The checkpoint records epoch 2. Its original executed training arguments were not independently reconstructed; these files evaluate the fixed predictor and do not specify a verified training recipe.

The analysis uses the first 32 real video frames, matched LV cavity tracings, attribution mass and standard IoU, and an area- and shape-preserving translated-mask control. The primary support budget is 20%; 10% and 30% are descriptive sensitivity analyses. Anatomical localization does not establish causal faithfulness or clinical validity. The old LFOR, ACS, FW-IoU and BDI artifacts elsewhere in this repository are historical and are not inputs to this protocol.

## Obtain and verify the checkpoint

The checkpoint is stored at [`../results/checkpoints/best.pt`](../results/checkpoints/best.pt) using Git LFS. A small pointer file is not the checkpoint. From the repository root:

```sh
git lfs install --local
git lfs pull --include="results/checkpoints/best.pt"
python -m pip install -r paper_reproduction/requirements.txt
python -B paper_reproduction/verify_checkpoint.py
```

Use a separate Python 3.10 environment. The requirements record the installed versions used by the existing experiment, including PyTorch 2.6.0 and torchvision 0.21.0 with CUDA 12.4. Checkpoint verification uses the CPU, checks the complete SHA256, rejects non-finite weights and requires a strict architecture match. It performs no data evaluation or training.

- Bytes: `125897468`
- SHA256: `fe2d4cb465c39f4634b548d31b9f6af8da6e4ec2c47c75022fef69013b8c1771`
- Configuration SHA256: `9f1d91e096924b419f0821d9b1fbdab65ca022e556d651f0c776ce5b05c89d6b`

## Analysis source and execution requirements

`run_localization.py` implements preprocessing, Grad-CAM, frame matching, localization and seeded controls. `model_recovered.py` defines the strict checkpoint architecture. `audit_cached_results.py` independently checks cached arrays and metric equations. `summarize_results.py` produces the video-level statistics and figures. `repair_seed_encoding.py` preserves score strings while serializing exact seed metadata. `freeze_protocol.py` and `package_acceptance.py` document the original freeze and acceptance procedure. They contain original project paths and must not be treated as general-purpose setup commands.

The eight archived Python scripts and YAML configuration are copied byte for byte. [`source_manifest.json`](source_manifest.json) records their hashes. Git attributes preserve their line endings so that a checkout does not silently invalidate the freeze. The added `verify_checkpoint.py` is a publication utility and was not part of the experimental run.

The code/weights addition excludes videos, annotations, cohort CSVs, prediction records, results, attribution caches and manuscript files. Obtain EchoNet-Dynamic through its [official access page](https://echonet.github.io/dynamic/), under the dataset provider's access conditions. Cohort IDs, frame ledgers, prediction checks and accepted outputs are in the existing [evidence bundle](https://drive.google.com/file/d/1hhY3PrQ4A4aVahXUxUx1tG6umf-Y3xrK/view); reviewer access to that Drive file must be arranged separately.

The YAML is an **archived execution configuration**, with the original Windows paths and hash guards. Full localization execution requires the external inputs listed there, CUDA, and path relocation on another machine. The freeze also lists the original repaired-data metadata as a provenance input. The cached-map auditor checks the original YAML hash. This release does not claim that an unmodified full analysis can run immediately on another machine: record any path or environment changes in a separate derivative configuration, preserve this archive, and review the corresponding hash guards rather than disabling them silently. The model weights and their CPU verification can be used without those cohort inputs.

The numerical self-check can be run without data after installing the dependencies:

```sh
python -B paper_reproduction/run_localization.py --config paper_reproduction/configs/q3q4_reconstruction_v1.yaml --phase selfcheck
```

No new experimental run or retraining was performed while preparing this publication package. Existing result files outside this directory remain historical material; they are not certified by the checkpoint publication.

## Upstream attribution

`official_echo_loader_snapshot.py` is an archived snapshot of the [official EchoNet loader](https://github.com/echonet/dynamic/blob/master/echonet/datasets/echo.py), used to verify the frame and polygon convention. It is not imported by the localization runner. Its upstream MIT licence is reproduced in [`NOTICE_EchoNet.txt`](NOTICE_EchoNet.txt). That notice applies to the upstream snapshot; it does not assign a new licence to other authored code or the checkpoint. The dataset access agreement is separate from the software licence.
