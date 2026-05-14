"""
EdgeVision V2 - Train
Usage:
    # Train từ đầu (chỉ HEAD)
    python scripts/train.py --data_dir ./dataset --epochs 50

    # Unfreeze 3 layer cuối backbone
    python scripts/train.py --data_dir ./dataset --epochs 50 --unfreeze_from 10 --lr 1e-4

    # Full fine-tune
    python scripts/train.py --data_dir ./dataset --epochs 50 --unfreeze_all --lr 5e-5

    # Resume + thêm class mới
    python scripts/train.py --data_dir ./dataset_v2 --resume ./exports/model.pth

Dataset structure:
    dataset/
        train/
            class_A/  *.jpg
            class_B/  *.jpg
        val/          (optional nhưng nên có)
            class_A/  *.jpg
            class_B/  *.jpg
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.append(str(Path(__file__).parent.parent))
from config import (
    train_transform, val_transform,
    BATCH_SIZE, NUM_WORKERS, EARLY_STOPPING_PATIENCE,
)
from model.classifier import EdgeClassifier


# ─── Early Stopping ────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Dừng training khi val_acc không tăng sau `patience` epochs.
    """
    def __init__(self, patience: int = EARLY_STOPPING_PATIENCE):
        self.patience   = patience
        self.counter    = 0
        self.best_acc   = 0.0
        self.should_stop = False
        self.best_loss  = float("inf")

    def step(self, val_acc: float, val_lost: float) -> bool:
        """
        Trả về True nếu val_acc tốt hơn (nên save model).
        Cập nhật counter và should_stop.
        """
        if val_acc > self.best_acc:
            self.best_acc  = val_acc
            self.counter   = 0
            return True  # improved → save
        elif val_acc == self.best_acc and val_lost < self.best_loss:
            # Nếu acc bằng nhau, ưu tiên loss thấp hơn
            self.best_loss = val_lost
            self.counter   = 0
            return True  # improved → save
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False  # not improved


# ─── Train / Eval ──────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct    += outputs.argmax(1).eq(labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total * 100


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        correct    += outputs.argmax(1).eq(labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total * 100


# ─── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*55}")
    print(f"  EdgeVision V2 Trainer")
    print(f"  Device  : {device}")
    print(f"  Data    : {args.data_dir}")
    print(f"  Epochs  : {args.epochs}  |  LR: {args.lr}  |  Patience: {args.patience}")
    print(f"{'='*55}\n")

    # ── Dataset ──
    data_dir  = Path(args.data_dir)
    train_dir = data_dir / "train"
    val_dir   = data_dir / "val"

    if not train_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy: {train_dir}")

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    class_names   = train_dataset.classes
    num_classes   = len(class_names)

    print(f"  Classes ({num_classes}): {class_names}")
    print(f"  Train   : {len(train_dataset)} ảnh")

    train_loader = DataLoader(
        train_dataset,
        batch_size  = args.batch_size,
        shuffle     = True,
        num_workers = NUM_WORKERS,
        pin_memory  = (device.type == "cuda"),
    )

    val_loader = None
    has_val    = val_dir.exists()
    if has_val:
        val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
        val_loader  = DataLoader(
            val_dataset,
            batch_size  = args.batch_size,
            num_workers = NUM_WORKERS,
        )
        print(f"  Val     : {len(val_dataset)} ảnh")

    print()

    # ── Model ──
    if args.resume and Path(args.resume).exists():
        print(f"[Resume] Load từ {args.resume}")
        model, _ = EdgeClassifier.load(args.resume, device=str(device))
        if num_classes != model.head[-1].out_features:
            print(f"  Class count thay đổi → replace head: {model.head[-1].out_features} → {num_classes}")
            model.replace_head(num_classes)
    else:
        model = EdgeClassifier(num_classes=num_classes)

    model.to(device)

    # ── Freeze strategy ──
    if args.unfreeze_all:
        model.unfreeze_all()
        print("[Freeze] Toàn bộ model được unfreeze")
    elif args.unfreeze_from >= 0:
        model.unfreeze_backbone(from_layer=args.unfreeze_from)
        print(f"[Freeze] Backbone unfreeze từ layer {args.unfreeze_from} trở đi")
    else:
        model.freeze_backbone()
        print("[Freeze] Backbone frozen — chỉ train HEAD")

    print("\n  Params:")
    model.print_params()
    print()

    # ── Optimizer ──
    # Dùng list comprehension — tránh bug của filter() iterator
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    # ── Training ──
    output_path   = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    early_stopping = EarlyStopping(patience=args.patience)

    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>8} | {'Val Acc':>7} | {'':>10} | {'Time':>5}")
    print("-" * 75)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        note = ""

        if val_loader:
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            improved = early_stopping.step(val_acc, val_loss)

            if improved:
                model.save(str(output_path), class_names=class_names)
                note = "← best ✓"

            if early_stopping.should_stop:
                print(f"{epoch:>6} | {train_loss:>10.4f} | {train_acc:>8.1f}% | {val_loss:>8.4f} | {val_acc:>6.1f}% | {note:<10} | {time.time()-t0:>4.1f}s")
                print(f"\n[Early Stop] Val acc không tăng sau {args.patience} epochs. Dừng tại epoch {epoch}.")
                break

            print(f"{epoch:>6} | {train_loss:>10.4f} | {train_acc:>8.1f}% | {val_loss:>8.4f} | {val_acc:>6.1f}% | {note:<10} | {time.time()-t0:>4.1f}s")

        else:
            # Không có val → save mỗi epoch
            model.save(str(output_path), class_names=class_names)
            note = "saved"
            print(f"{epoch:>6} | {train_loss:>10.4f} | {train_acc:>8.1f}% | {'N/A':>8} | {'N/A':>7} | {note:<10} | {time.time()-t0:>4.1f}s")

    print("-" * 75)
    print(f"\n[Done] Model saved → {output_path}")
    if val_loader:
        print(f"[Done] Best Val Acc: {early_stopping.best_acc:.1f}%")


# ─── Args ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EdgeVision V2 - Train")

    # Data
    parser.add_argument("--data_dir",   type=str, required=True)
    parser.add_argument("--output",     type=str, default="./exports/model.pth")
    parser.add_argument("--resume",     type=str, default=None)

    # Training
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch_size", type=int,   default=BATCH_SIZE)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--patience",   type=int,   default=EARLY_STOPPING_PATIENCE)

    # Freeze
    parser.add_argument("--unfreeze_from", type=int, default=-1,
                        help="Unfreeze backbone từ layer N (0=toàn bộ). Default: -1 (freeze all)")
    parser.add_argument("--unfreeze_all",  action="store_true")

    args = parser.parse_args()
    main(args)
