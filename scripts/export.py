"""
EdgeVision V2 - Export
Usage:
    python scripts/export.py --model ./exports/model.pth --format onnx
    python scripts/export.py --model ./exports/model.pth --format openvino
    python scripts/export.py --model ./exports/model.pth --format tensorrt --fp16
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent.parent))
from config import IMAGE_SIZE
from model.classifier import EdgeClassifier

DUMMY_INPUT_SHAPE = (1, 3, IMAGE_SIZE, IMAGE_SIZE)


# ─── ONNX ──────────────────────────────────────────────────────────────────────

def export_onnx(model, output_dir: Path, opset: int = 12) -> Path:
    model.eval()
    dummy   = torch.randn(*DUMMY_INPUT_SHAPE)
    onnx_path = output_dir / "model.onnx"

    torch.onnx.export(
        model, dummy, str(onnx_path),
        opset_version  = opset,
        input_names    = ["input"],
        output_names   = ["output"],
        dynamic_axes   = {"input": {0: "batch"}, "output": {0: "batch"}},
        do_constant_folding = True,
    )

    try:
        import onnx
        onnx.checker.check_model(onnx.load(str(onnx_path)))
        print(f"[ONNX] ✓ Export OK → {onnx_path}")
    except ImportError:
        print(f"[ONNX] Export → {onnx_path}  (pip install onnx để verify)")

    return onnx_path


# ─── OpenVINO ──────────────────────────────────────────────────────────────────

def export_openvino(onnx_path: Path, output_dir: Path):
    ov_dir = output_dir / "openvino"
    ov_dir.mkdir(exist_ok=True)

    try:
        from openvino.tools.mo import convert_model
        from openvino.runtime import serialize
        ov_model = convert_model(str(onnx_path))
        serialize(ov_model, str(ov_dir / "model.xml"))
        print(f"[OpenVINO] ✓ Export OK → {ov_dir / 'model.xml'}")
    except ImportError:
        import subprocess
        result = subprocess.run(
            ["mo", "--input_model", str(onnx_path), "--output_dir", str(ov_dir), "--model_name", "model"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"[OpenVINO] ✓ Export OK → {ov_dir / 'model.xml'}")
        else:
            print(f"[OpenVINO] ✗ Lỗi: {result.stderr.strip()}")
            print("  → pip install openvino openvino-dev")


# ─── TensorRT ──────────────────────────────────────────────────────────────────

def export_tensorrt(onnx_path: Path, output_dir: Path, fp16: bool = True):
    trt_path = output_dir / "model.trt"
    cmd = ["trtexec", f"--onnx={onnx_path}", f"--saveEngine={trt_path}", "--workspace=1024"]
    if fp16:
        cmd.append("--fp16")

    import subprocess
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print(f"[TensorRT] ✓ Export OK → {trt_path}")
    else:
        print(f"[TensorRT] ✗ Lỗi khi chạy trtexec")
        print("  → Đảm bảo TensorRT đã cài và trtexec có trong PATH")


# ─── Inference helper ──────────────────────────────────────────────────────────

def write_infer_helper(output_dir: Path, class_names: list):
    """Tạo infer.py mẫu dùng ONNX Runtime."""
    code = f'''"""
Inference với ONNX Runtime — không cần PyTorch
Usage: python infer.py --image ./test.jpg
"""
import argparse
import numpy as np
import onnxruntime as ort
from PIL import Image

CLASS_NAMES  = {class_names}
IMAGE_SIZE   = {IMAGE_SIZE}
CROP_SIZE    = {IMAGE_SIZE + 16}
MEAN         = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD          = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    # Resize → CenterCrop (match val_transform)
    img = img.resize((CROP_SIZE, CROP_SIZE))
    left = (CROP_SIZE - IMAGE_SIZE) // 2
    img  = img.crop((left, left, left + IMAGE_SIZE, left + IMAGE_SIZE))
    arr  = np.array(img, dtype=np.float32) / 255.0
    arr  = (arr - MEAN) / STD
    arr  = arr.transpose(2, 0, 1)[np.newaxis, :]
    return arr.astype(np.float32)


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def predict(session, image_path: str):
    inp   = preprocess(image_path)
    out   = session.run(None, {{"input": inp}})[0]
    probs = softmax(out[0])
    idx   = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx]), list(zip(CLASS_NAMES, probs.tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="./model.onnx")
    parser.add_argument("--image", type=str, required=True)
    args = parser.parse_args()

    sess        = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    label, conf, top = predict(sess, args.image)
    print(f"Result : {{label}} ({{conf*100:.1f}}%)")
    print(f"Top    : {{', '.join(f\'{{n}}: {{c:.1%}}\' for n,c in top)}}")
'''
    (output_dir / "infer.py").write_text(code)
    print(f"[Helper] ✓ infer.py → {output_dir / 'infer.py'}")


# ─── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    print(f"\n{'='*50}")
    print(f"  EdgeVision V2 Exporter")
    print(f"  Model  : {args.model}")
    print(f"  Format : {args.format}")
    print(f"{'='*50}\n")

    model, class_names = EdgeClassifier.load(args.model, device="cpu")
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ONNX luôn export trước (base cho các format khác)
    onnx_path = export_onnx(model, output_dir, opset=args.opset)

    if args.format == "openvino":
        export_openvino(onnx_path, output_dir)
    elif args.format == "tensorrt":
        export_tensorrt(onnx_path, output_dir, fp16=args.fp16)

    write_infer_helper(output_dir, class_names)

    print(f"\n[Done] Output → {output_dir}")
    print(f"[Done] Classes: {class_names}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EdgeVision V2 - Export")
    parser.add_argument("--model",      type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./exports")
    parser.add_argument("--format",     type=str, default="onnx",
                        choices=["onnx", "openvino", "tensorrt"])
    parser.add_argument("--opset",      type=int,  default=12)
    parser.add_argument("--fp16",       action="store_true")
    args = parser.parse_args()
    main(args)
