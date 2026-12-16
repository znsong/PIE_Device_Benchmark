# PIE Classification Backends

Classification backends for pedestrian crossing prediction.

- `static_r18`: final observation frame → ResNet-18.
- `device_r18`: supplied temporal state map → ResNet-18.
- `r18_lstm`: shared per-frame ResNet-18 → LSTM.
- `r3d_18`: observation frame volume → R3D-18.

The single-frame and Device-state models share the same ResNet-18 architecture and classification head, with independently trained weights.

## Usage

Python 3.10 or newer, with a compatible PyTorch/torchvision installation.

```bash
pip install -r requirements.txt
python main.py smoke
```

Set input paths and experiment settings in `config.yaml`, then run:

```bash
python main.py benchmark --seeds 42,43,44
```

Frame inputs use NPZ arrays named `frames`: `(16, 224, 224, 3)`, `uint8`. The Device backend takes precomputed state maps from `paths.state_cache_root`: NPZ arrays named `state`, `(224, 224, 3)`, `float32`, values in `[0, 1]`. Use matching sample IDs and observation windows across models. Outputs are saved under `outputs/`.

## Reference figure

Comparison from the completed full-pipeline experiments.

![Benchmark comparison](figure/benchmark_comparison.png)

- **Test performance:** bars show the mean and error bars the sample standard deviation across seeds 42, 43 and 44, evaluated on the same held-out test windows.
- **Backend MACs:** computation per sample, with one multiply–accumulate counted as one MAC and G = 10⁹. Temporal state generation is excluded. The 2D systems use THOP; R3D-18 counts Conv3d/Linear operations from output shapes.
- **Software latency:** batch-one inference with inputs already on the GPU. The Device bar includes state generation in the original experiment; video decoding, disk I/O and CPU-to-GPU transfer are outside the timing. New runs of this backend code report backend latency.
- **Input and parameters:** backend input is the number of scalar tensor elements supplied to the classifier; parameter count is the total number of model parameters.
