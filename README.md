# EdgeVision V2

MobileNetV3-Small + Linear Probe Head — PyTorch  
Thiết kế lại từ V1, fix toàn bộ bug đã gặp.

---

## Cấu trúc

```
edge_vision_v2/
├── config.py               ← Single source of truth: transform, normalize, hyperparams
├── model/
│   └── classifier.py       ← Model definition
├── scripts/
│   ├── train.py            ← Training + Early Stopping
│   ├── predict.py          ← Inference
│   └── export.py           ← Export ONNX / OpenVINO / TensorRT
└── exports/                ← Output models
```

---

## Những gì đã fix so với V1

| Bug V1 | Fix V2 |
|---|---|
| Normalize khác nhau train/infer | Config tập trung, import chung |
| Augment trong infer transform | `infer_transform = val_transform` alias |
| `Resize(224)` thay vì `CenterCrop` | `CenterCrop(224)` match train |
| `filter()` optimizer bug | List comprehension |
| Gradient không flow qua head phức tạp | Linear probe đơn giản |
| Không có early stopping | `EarlyStopping` class rõ ràng |
| Save/load không nhất quán | `strict=True` load, raise error nếu mismatch |

---

## Dataset structure

```
dataset/
├── train/
│   ├── OK/    *.jpg
│   └── NG/    *.jpg
└── val/
    ├── OK/    *.jpg
    └── NG/    *.jpg
```

---

## Sử dụng

### Train cơ bản
```bash
python scripts/train.py --data_dir ./dataset --epochs 50
```

### Fine-tune backbone (nếu accuracy chưa đủ)
```bash
python scripts/train.py --data_dir ./dataset --epochs 50 --unfreeze_from 10 --lr 1e-4
```

### Thêm class mới
```bash
python scripts/train.py --data_dir ./dataset_v2 --resume ./exports/model.pth
```

### Predict
```bash
python scripts/predict.py --model ./exports/model.pth --folder ./test_images
```

### Export
```bash
python scripts/export.py --model ./exports/model.pth --format onnx
python scripts/export.py --model ./exports/model.pth --format openvino
python scripts/export.py --model ./exports/model.pth --format tensorrt --fp16
```

---

## Early Stopping

Mặc định dừng sau **7 epochs** val_acc không tăng.  
Tuỳ chỉnh:
```bash
--patience 10
```

---

## Model params

| Component | Params | Trainable (default) |
|---|---|---|
| Backbone (frozen) | ~927K | ✗ |
| Head Linear(576→N) | ~1.2K | ✓ |

Model size: ~3.5MB
