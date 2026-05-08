"""
EdgeVision V2 - Predict
Usage:
    # Single image
    python scripts/predict.py --model ./exports/model.pth --image ./test.jpg

    # Folder
    python scripts/predict.py --model ./exports/model.pth --folder ./test_images

    # Thay đổi threshold
    python scripts/predict.py --model ./exports/model.pth --folder ./test_images --threshold 0.8
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.append(str(Path(__file__).parent.parent))
from config import infer_transform, SUPPORTED_EXT
from model.classifier import EdgeClassifier


# ─── Predict single image ──────────────────────────────────────────────────────

@torch.no_grad()
def predict_image(model, image_path: str, class_names: list, device):
    img    = Image.open(image_path).convert("RGB")
    tensor = infer_transform(img).unsqueeze(0).to(device)  # import từ config

    logits = model(tensor)
    probs  = torch.softmax(logits, dim=1)[0]

    conf, idx = probs.max(0)
    label     = class_names[idx.item()]

    top_all = sorted(
        [(class_names[i], probs[i].item()) for i in range(len(class_names))],
        key=lambda x: x[1], reverse=True
    )

    return label, conf.item(), top_all


# ─── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, class_names = EdgeClassifier.load(args.model, device=str(device))
    model.eval()

    print(f"\nModel   : {args.model}")
    print(f"Classes : {class_names}")
    print(f"Device  : {device}")
    print(f"Threshold: {args.threshold:.0%}\n")
    print(f"{'Status':<6} {'File':<40} {'Predict':<12} {'Conf':>6}  Top classes")
    print("-" * 90)

    # Collect images
    if args.image:
        images = [Path(args.image)]
    elif args.folder:
        folder = Path(args.folder)
        images = sorted([p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_EXT])
        if not images:
            print(f"Không tìm thấy ảnh trong {folder}")
            return
    else:
        print("Cần --image hoặc --folder")
        return

    results = []
    correct_threshold = 0

    for img_path in images:
        try:
            label, conf, top_all = predict_image(model, str(img_path), class_names, device)
        except Exception as e:
            print(f"{'ERR':<6} {img_path.name:<40} Error: {e}")
            continue

        status = "✓" if conf >= args.threshold else "?"
        if conf >= args.threshold:
            correct_threshold += 1

        top_str = "  ".join(f"{n}:{c:.0%}" for n, c in top_all)
        print(f"{status:<6} {img_path.name:<40} {label:<12} {conf:>5.1%}  {top_str}")

        results.append({
            "file"  : str(img_path),
            "label" : label,
            "conf"  : conf,
            "top"   : top_all,
        })

    print("-" * 90)
    print(f"Total: {len(results)} ảnh | Above threshold ({args.threshold:.0%}): {correct_threshold}/{len(results)}\n")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EdgeVision V2 - Predict")
    parser.add_argument("--model",     type=str, required=True)
    parser.add_argument("--image",     type=str, default=None)
    parser.add_argument("--folder",    type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    main(args)
