import hashlib
import json
import platform
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
from PIL import Image

PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "trt": "TensorrtExecutionProvider",
    "trt16": "TensorrtExecutionProvider",
}


def cpu_model():
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_input(path, shape):
    """Centered RGB letterbox, Ultralytics-style pad value, batch of one."""
    if (
        len(shape) != 4
        or list(shape[:2]) != [1, 3]
        or not all(isinstance(x, int) and 0 < x <= 4096 for x in shape[2:])
    ):
        raise ValueError(f"Expected static [1,3,H,W], max 4096 px. Got {shape}")
    h, w = shape[2:]
    with Image.open(path) as source:
        image = source.convert("RGB")
    ratio = min(w / image.width, h / image.height)
    iw, ih = [max(1, round(s * ratio)) for s in image.size]
    canvas = Image.new("RGB", (w, h), (114, 114, 114))
    canvas.paste(
        image.resize((iw, ih), Image.Resampling.BILINEAR),
        ((w - iw) // 2, (h - ih) // 2),
    )
    return np.ascontiguousarray(
        np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    )


def summarize(ms):
    a = np.asarray(ms, dtype=np.float64)
    if not a.size or not np.isfinite(a).all() or a.min() <= 0:
        raise ValueError("All latency samples must be positive and finite")
    return {
        "mean": float(a.mean()),
        "p50": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "fps": float(1000 / a.mean()),
    }


def measure(infer, warmup, runs):
    for _ in range(warmup):
        infer()
    samples = []
    for _ in range(runs):
        start = perf_counter_ns()
        output = infer()
        elapsed = perf_counter_ns() - start
        samples.append(elapsed / 1e6)
        del output
    return samples


def plan(backend, available):
    primary = PROVIDERS[backend]
    if primary not in available:
        raise RuntimeError(
            f"{primary} unavailable. Found {available}. No CPU substitution. "
            "Check ONNX Runtime GPU, CUDA and driver versions."
        )
    if backend.startswith("trt"):
        providers = [(primary, {"trt_fp16_enable": backend == "trt16"})]
        if PROVIDERS["cuda"] in available:
            providers.append(PROVIDERS["cuda"])
        return providers + [PROVIDERS["cpu"]]
    if backend == "cuda":
        return [(primary, {"use_tf32": "0"}), PROVIDERS["cpu"]]
    return [primary]


def session(path, backend, threads, profile=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if profile:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile)
    providers = plan(backend, ort.get_available_providers())
    sess = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    sess.disable_fallback()
    if sess.get_providers()[0] != PROVIDERS[backend]:
        raise RuntimeError(f"Provider failed to initialize: {backend}. Aborting.")
    return sess


def placement(events, backend):
    counts = Counter(
        e["args"]["provider"]
        for e in events
        if e.get("cat") == "Node" and e.get("args", {}).get("provider")
    )
    if counts[PROVIDERS[backend]] == 0:
        raise RuntimeError(f"No profiled nodes ran on {backend}. Observed {dict(counts)}.")
    return dict(counts)


def validate(outputs, reference):
    if len(outputs) != len(reference) or not outputs:
        raise ValueError("Output count mismatch")
    diffs = []
    for actual, ref in zip(outputs, reference):
        if ref.shape != actual.shape or not ref.size:
            raise ValueError("Invalid output shapes")
        if not np.isfinite(actual).all() or not np.isfinite(ref).all():
            raise ValueError("Non-finite model output")
        diffs.append(float(np.max(np.abs(actual.astype(np.float64) - ref))))
    return max(diffs)


def benchmark(model, image, backend, threads, warmup, runs):
    primary = PROVIDERS[backend]
    plan(backend, ort.get_available_providers())
    ref = session(model, "cpu", threads)
    inputs = ref.get_inputs()
    if len(inputs) != 1 or inputs[0].type != "tensor(float)":
        raise ValueError("Expected one FP32 image input")
    x = prepare_input(image, inputs[0].shape)
    feed = {inputs[0].name: x}
    reference = ref.run(None, feed)
    del ref
    # Audit actual placement outside the measurement session. Profiling adds overhead.
    with tempfile.TemporaryDirectory() as tmp:
        probe = session(model, backend, threads, Path(tmp) / "audit")
        probe.run(None, feed)
        events = json.loads(Path(probe.end_profiling()).read_text(encoding="utf-8"))
        nodes = placement(events, backend)
        del probe
    measured = session(model, backend, threads)

    def infer():
        return measured.run(None, feed)

    diff = validate(infer(), reference)
    samples = measure(infer, warmup, runs)
    return {
        "model": model.name,
        "sha256": sha256(model),
        "shape": list(x.shape),
        "tensor_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        "backend": backend,
        "primary": primary,
        "nodes": nodes,
        "max_abs_delta": diff,
        "samples": samples,
        **summarize(samples),
    }
