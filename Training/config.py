import torch

CONFIG = {
    "epochs": 100,  # Number of epochs for training
    "img_size": 384,  # Image size (height and width)
    "batch_size": 13,  # Scans per optimizer step
    "valid_batch_size": 13,  # Scans per validation batch
    "slices_per_scan": 12,
    "pretrained": True,
    "learning_rate": 0.00008,  # Learning rate for optimizer
    "weight_decay": 0.0005,  # Weight decay for optimizer
    "device": torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ),  # Device to use for training (GPU if available)
}
