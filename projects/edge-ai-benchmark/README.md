# Edgebench · Edge AI Performance Benchmark

**YOLO11n averaged 57.33 FPS on a cloud CPU. One call still missed the 30 FPS deadline.** Edgebench records each inference so you can see when a model stalls, compare input sizes and check which execution providers ran the graph.

[Read the experiment](docs/frame-budget.md) · [Recalculate the frame budget](docs/budget.py) · [Inspect the run metadata](docs/example/results.json)

[Windows quick start in Turkish](BASLA.md) · [Raw samples](docs/example/samples.csv) · [Example report](docs/example/report.html) · [Measurement code](edgebench/core.py)

[![YOLO11n CPU latency at 320 and 640 pixels relative to a 33.33 ms frame budget](docs/latency.svg)](docs/frame-budget.md)

## First experiment

A single cloud CPU run using real pretrained YOLO11n weights and the Ultralytics bus image. The host reported AMD EPYC 9V74, Linux x86-64. ONNX Runtime 1.24.4 used two intra-op threads per session. Each case had 15 warm-up calls followed by 100 timed calls.

| Input | Mean ms | P50 ms | P95 ms | P99 ms | Serial FPS | Within 33.33 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 320 × 320 | 17.44 | 16.00 | 22.25 | 29.28 | 57.33 | 99/100 |
| 640 × 640 | 70.50 | 72.83 | 89.57 | 96.65 | 14.18 | 0/100 |

Doubling each image dimension quadrupled the pixels. Mean latency grew by about 4.04× in this run. At 320 px, even the 95th percentile left about 11 ms for the rest of a 30 FPS pipeline. At 640 px every inference exceeded the full frame budget. Repeat on your target device before choosing a resolution. Smaller inputs can hurt detection accuracy, which this experiment does not measure.

The example covers CPU execution only. CUDA, TensorRT and Jetson results are pending physical device tests. Shared CPU load varies. Treat the 99th percentile from 100 samples as exploratory.

## Run locally

```sh
git clone --depth 1 https://github.com/Mert3ren/Mert3ren.git
cd Mert3ren/projects/edge-ai-benchmark
```

Use a fresh Python 3.12 environment on x86-64. On Windows, double-click **start-windows.cmd** and choose 1 for CPU or 2 for CPU + CUDA. The launcher installs dependencies into separate local environments. For a manual CPU run on Linux x86-64, use the following commands.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
# On Linux x86-64, install the CPU build for the exporter to avoid CUDA downloads.
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-export.txt
python prepare.py
python -m edgebench --warmup 15 --runs 100 --label "Local CPU" --open
```

The first export downloads the official weights and checks their SHA-256 before loading. The two static FP32 graphs use opset 17, batch 1 and no embedded NMS. Export regenerates the default files in `models/`. Keep custom files elsewhere. Once the assets exist, the benchmark itself runs offline without PyTorch. The sample image and weights are excluded from version control.

For your own trusted model, install the runtime requirements only and supply `--models my-model.onnx --image photo.jpg`. Inputs must be static FP32 NCHW RGB tensors of shape [1,3,H,W] with values from zero to one. Use a single-file ONNX graph and numeric tensor outputs. Adapt the preprocessor before using a model with different normalization.

## Compare providers

In a separate x86-64 environment with an NVIDIA driver and the same exported files, install `requirements-gpu.txt` instead of `requirements.txt`. Use only one ONNX Runtime distribution per environment.

```sh
python -m pip install -r requirements-gpu.txt
python -m edgebench --list
python -m edgebench --backends cpu cuda --runs 300 --label "RTX 4060 laptop, AC power"
# Requires a compatible TensorRT installation and provider
python -m edgebench --backends cuda trt trt16 --runs 300 --label "TensorRT comparison"
```

The label is supplied by the operator. It does not detect the GPU. CUDA requests TF32 off. The trt16 option enables FP16 optimizations where supported. TensorRT can partition the graph across TensorRT, CUDA and CPU. The report includes provider event counts from a separate profiled session, not the percentage of time on each device. A missing primary provider or zero observed events on it stops the run. If a case fails the matrix is aborted without writing partial results. TensorRT initialization may take several minutes.

**Jetson Orin NX.** Export on the workstation and copy the same ONNX models and input image to the board. Use a JetPack-compatible ONNX Runtime build, NumPy and Pillow in the board environment. Skip the desktop requirements and exporter there. Check providers with `python3 -m edgebench --list`, then start with one backend. Record JetPack, board power mode, thermal conditions and clock settings alongside your results. No engine file is transferred between devices.

## Inspect a run

Open [the sample report](docs/example/report.html) after cloning the repository. Choose an input size, hover over latency spikes or export samples. The report is a self-contained HTML file and requires no server.

<details>
<summary>Dashboard preview</summary>

![Local report with percentile cards, an interactive trace and a case table](docs/report.png)

</details>

## Measurement design

1. Load a single image, resize with bilinear interpolation, center it on an RGB canvas filled with 114, normalize and convert to contiguous NCHW.
2. Compute the CPU reference and audit node placement in a separate session. Verify output shapes and finite values. Log maximum absolute deviation against the CPU output. This diagnostic has no automatic accuracy threshold.
3. Warm up a fresh session and measure sequential synchronous `session.run` calls with a monotonic high-resolution clock. Inputs and outputs reside on the host at the timing boundaries. Transfers and runtime dispatch are included. Session creation, profiling, image preparation, output decoding, NMS and rendering are excluded.
4. Compute FPS as 1,000 divided by mean milliseconds. Percentiles use linear interpolation. No outliers are removed. Cases run sequentially in CLI order.
5. Inspect `runs/<timestamp>/report.html` locally. Select a case, hover over individual samples and export CSV. The directory also contains `results.json` with hashes and runtime metadata plus `samples.csv` with every timed call.

For comparisons, reuse the exact exported graphs and image, check model and tensor hashes and hold batch size and thread count constant. Re-exporting can change metadata. Repeat at least three times, alternate provider order and record temperature and power mode. The example is a single run on a repeated image and does not characterize camera throughput or mAP.

## Check the code

```sh
python -m pip install -r requirements.txt onnx==1.20.1
python -m unittest discover -s tests -v
```

Use a CPU environment for these commands. The suite builds a small ONNX graph in memory to exercise real inference without downloading weights. The [workflow template](.github/workflows/checks.yml) targets Linux and Windows when this directory is used as a standalone repository. It is inactive inside this profile repository. No GPU is required for the tests.

## Upstream resources

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) and [ONNX export](https://docs.ultralytics.com/modes/export/). The upstream distribution supplies the model and image. Review [Ultralytics licensing](https://www.ultralytics.com/license) before redistribution.
- ONNX Runtime [CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) and [TensorRT](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) compatibility guides.
