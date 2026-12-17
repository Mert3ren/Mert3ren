import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import PIL

from .core import PROVIDERS, benchmark, cpu_model, sha256


def save(data, out):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    template = Path(__file__).with_name("report.html").read_text(encoding="utf8")
    html = template.replace("__BENCH_DATA__", payload.replace("<", "\\u003c"))
    out.mkdir(parents=True, exist_ok=False)
    (out / "results.json").write_text(payload + "\n", encoding="utf8")
    (out / "report.html").write_text(html, encoding="utf8")
    with (out / "samples.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "backend", "height", "width", "iteration", "latency_ms"])
        for i, row in enumerate(data["cases"], 1):
            for j, value in enumerate(row["samples"], 1):
                writer.writerow([i, row["backend"], *row["shape"][2:], j, value])


def main():
    p = argparse.ArgumentParser(
        description="Benchmark fixed-shape ONNX models with host input and output."
    )
    p.add_argument(
        "--models",
        nargs="+",
        type=Path,
        default=[Path(f"models/yolo11n-{n}.onnx") for n in [320, 640]],
    )
    p.add_argument("--image", type=Path, default=Path("models/bus.jpg"))
    p.add_argument("--backends", nargs="+", choices=PROVIDERS, default=["cpu"])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--label", help="Hardware name or experimental condition (self-reported)")
    p.add_argument("--out", type=Path, help="New directory. Existing directories are protected.")
    p.add_argument("--list", action="store_true", help="Show providers and exit")
    p.add_argument("--open", action="store_true", help="Open the completed report in your browser")
    args = p.parse_args()
    if args.list:
        print(ort.get_available_providers())
        return
    if args.runs < 1 or args.threads < 1 or args.warmup < 0:
        p.error("Require runs and threads >= 1, warmup >= 0")
    for file in [*args.models, args.image]:
        if not file.is_file():
            p.error(f"Missing {file}. Run python prepare.py or supply --models and --image.")
    if (
        any(b != "cpu" for b in args.backends)
        and hasattr(ort, "preload_dlls")
        and PROVIDERS["cuda"] in ort.get_available_providers()
        and platform.machine().lower() not in ("aarch64", "arm64")
    ):
        ort.preload_dlls()
    stamp = datetime.now(timezone.utc)
    out = args.out or Path("runs") / stamp.strftime("%Y%m%d-%H%M%S-%f")
    if out.exists():
        p.error(f"{out} already exists. Choose a new directory.")
    data = {
        "version": 1,
        "timestamp": stamp.isoformat(timespec="seconds"),
        "label": args.label or "Local run",
        "cpu": cpu_model(),
        "os": platform.system() + " " + platform.machine(),
        "python": platform.python_version(),
        "ort": ort.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "threads": args.threads,
        "warmup": args.warmup,
        "runs": args.runs,
        "image": args.image.name,
        "image_sha256": sha256(args.image),
        "cases": [],
    }
    for model in args.models:
        for backend in args.backends:
            case = benchmark(model, args.image, backend, args.threads, args.warmup, args.runs)
            data["cases"].append(case)
            print(
                f"{model.name} | {backend} | p50 {case['p50']:.2f} ms | p95 {case['p95']:.2f} ms "
                f"| {case['fps']:.1f} FPS | nodes {case['nodes']} | max delta {case['max_abs_delta']:.5g}",
                flush=True,
            )
    save(data, out)
    report = (out / "report.html").resolve()
    print(report)
    if args.open:
        import webbrowser

        webbrowser.open(report.as_uri())


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"Benchmark stopped: {exc}")
