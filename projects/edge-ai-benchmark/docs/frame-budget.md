# Why 57 FPS still missed a 30 FPS deadline

[Edgebench](../README.md) · [Timing code](../edgebench/core.py) · [All 200 measurements](example/samples.csv)

At 30 frames per second a new frame arrives every 33.33 ms. If the application processes frames one at a time, how often will the detector finish before the next frame arrives?

I tested the same pretrained YOLO11n weights at two input sizes. At 320 × 320 the model averaged **57.33 inferences per second**. On the twelfth call it took **41.72 ms**. Even with no camera or rendering overhead, that call ran 8.38 ms past the next frame boundary.

![Latency per timed call at both resolutions. The orange line marks 33.33 ms. The twelfth 320-pixel call crosses that line.](latency.svg)

Each line represents a separate run. Matching positions on the horizontal axis indicate iteration numbers, not simultaneous measurements.

## From a camera frame to a timing sample

I exported two fixed-shape FP32 ONNX graphs from the same checkpoint, then prepared the same bus photograph for each graph. The timer surrounds a synchronous ONNX Runtime call with batch size one. A warm-up of 15 calls precedes the 100 timed calls per graph.

The input is already a normalized RGB tensor when the clock starts. The clock stops as soon as the host receives the model outputs. This includes any host/device transfers required by the call. Camera capture, preprocessing, box decoding, non-maximum suppression and rendering fall outside the measurement.

The CPU baseline used two intra-op threads on a Linux cloud host reporting an AMD EPYC 9V74. The [run record](example/results.json) includes the input tensor hashes, model hashes, software versions and all timings.

## What changes if the rest of the pipeline takes 8 ms?

For a sequential pipeline, the available inference time is `1,000 / target FPS − time spent elsewhere`. We can apply different budgets to the same measurements. The extra 8 ms and 12 ms below are **hypothetical costs**, held constant across frames.

| Assumed time outside inference | Inference budget | 320 × 320 within budget | 640 × 640 within budget |
| ---: | ---: | ---: | ---: |
| 0 ms | 33.33 ms | 99 / 100 | 0 / 100 |
| 8 ms | 25.33 ms | 97 / 100 | 0 / 100 |
| 12 ms | 21.33 ms | 83 / 100 | 0 / 100 |

At 320 × 320 the median call took 16.00 ms. A 12 ms processing cost would bring that to 28.00 ms, comfortably below the deadline. Yet **17 of the 100 samples** would exceed it. This is why I kept individual timings alongside throughput. If stages overlap, measure the complete pipeline and its queueing behavior directly.

## The 640-pixel trace changed halfway through

The median fell from **87.84 ms** in the first 50 samples to **52.18 ms** in the last 50. The runtime did not record scheduler activity, competing processes or CPU clock frequency, so the cause is unknown. The fastest call still took 49.93 ms. For this run, even the faster half could not meet the 30 FPS deadline.

Doubling the side length multiplied the pixel count by four. Mean latency rose by 4.04×. That ratio describes this experiment. A shared host and fixed test order make it a weak basis for predicting a different device's performance.

## Before choosing a deployment configuration

I would start the next end-to-end trial at 320 × 320. The decision still needs two checks.

1. **Accuracy.** Compare both models on the same labeled validation split, including small objects. Repeating one image measures runtime variation and cannot establish mAP.
2. **Sustained performance.** Compare CPU, CUDA and TensorRT on the same device. Alternate test order, keep the input hashes fixed, record power mode and temperature, and repeat each configuration. Inspect the provider audit for operations that ran on CPU.

The current measurements cover the cloud CPU. RTX 4060 and Jetson Orin NX measurements remain open.

## Reproduce the budget calculation

From the project directory, run `python docs/budget.py`. To try a different target, run `python docs/budget.py --fps 25 --overhead 0 5 10`. Both commands use the saved samples and the Python standard library. Use `python docs/plot_latency.py` to regenerate the figure from the original two traces.
