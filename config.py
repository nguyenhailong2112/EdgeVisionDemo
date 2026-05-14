"""
EdgeVision V2 - Central Config
Tất cả hyperparameter, transform, path đều định nghĩa tại đây.
Train / Val / Infer đều import từ file này — không định nghĩa lại ở nơi khác.
"""

from torchvision import transforms

# ─── Image ─────────────────────────────────────────────────────────────────────
IMAGE_SIZE  = 224   # input size của model
CROP_SIZE   = 240   # resize trước khi crop

# Normalize — dùng chung train / val / infer

_MEAN = [0.485, 0.456, 0.406]  # ImageNet mean — phù hợp với pretrained backbone
_STD  = [0.229, 0.224, 0.225]  # ImageNet std

# Thay ImageNet normalize
# _MEAN = [0.5, 0.5, 0.5]
# _STD  = [0.5, 0.5, 0.5]

# ─── Transforms ────────────────────────────────────────────────────────────────
# Train: augment nhẹ phù hợp môi trường cố định
train_transform = transforms.Compose([
    transforms.Resize((CROP_SIZE, CROP_SIZE)),
    transforms.RandomCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=_MEAN, std=_STD),
])

# Val / Infer: không augment, CenterCrop để match train distribution
val_transform = transforms.Compose([
    transforms.Resize((CROP_SIZE, CROP_SIZE)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=_MEAN, std=_STD),
])

# Alias — infer luôn dùng val_transform, không bao giờ định nghĩa riêng
infer_transform = val_transform

# ─── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE              = 2
NUM_WORKERS             = 2
EARLY_STOPPING_PATIENCE = 10    # dừng nếu val_acc không tăng sau N epochs

# ─── Supported image extensions ────────────────────────────────────────────────
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
