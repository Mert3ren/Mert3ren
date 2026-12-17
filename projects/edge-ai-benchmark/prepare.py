"""Export the same trusted YOLO11n weights at two fixed input sizes."""

import hashlib
import os
import shutil
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"
import onnx
from ultralytics import YOLO
from ultralytics.utils import ASSETS
from ultralytics.utils.downloads import attempt_download_asset


def main():
    root = Path(__file__).resolve().parent
    folder = root / "models"
    folder.mkdir(exist_ok=True)
    os.chdir(folder)
    # Resolve the upstream asset in this directory. Never use untrusted .pt files.
    weights = Path(attempt_download_asset("yolo11n.pt", release="v8.4.0"))
    expected = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != expected:
        raise SystemExit("Unexpected yolo11n.pt digest. Check the source before loading it.")
    shutil.copyfile(ASSETS / "bus.jpg", "bus.jpg")
    for size in (320, 640):
        model = YOLO(str(weights))
        exported = Path(
            model.export(
                format="onnx",
                imgsz=size,
                batch=1,
                dynamic=False,
                device="cpu",
                opset=17,
                simplify=False,
                nms=False,
            )
        )
        onnx.checker.check_model(str(exported))
        exported.replace(folder / f"yolo11n-{size}.onnx")
    print("Ready. Run python -m edgebench")


if __name__ == "__main__":
    main()
