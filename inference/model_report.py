"""
Extract all metadata, training args, and evaluation metrics from best.pt
"""
import sys
import json
from pathlib import Path

def main():
    from ultralytics import YOLO
    import torch

    model = YOLO("best.pt")

    print("=" * 70)
    print("  MODEL METADATA REPORT")
    print("=" * 70)

    # 1. Model architecture
    print("\n── 1. Architecture ──")
    print(f"  Task         : {model.task}")
    print(f"  Model type   : {model.ckpt.get('model_name', 'N/A') if model.ckpt else 'N/A'}")
    print(f"  Base model   : {model.ckpt.get('train_args', {}).get('model', 'N/A') if model.ckpt else 'N/A'}")

    # 2. Input size
    print("\n── 2. Input Size ──")
    train_args = model.ckpt.get('train_args', {}) if model.ckpt else {}
    print(f"  Training imgsz : {train_args.get('imgsz', 'N/A')}")
    print(f"  Stride         : {model.model.stride.tolist() if hasattr(model.model, 'stride') else 'N/A'}")

    # 3. Classes
    print("\n── 3. Classes ──")
    print(f"  Number of classes: {len(model.names)}")
    for k, v in model.names.items():
        print(f"    {k}: {v}")

    # 4. Training configuration
    print("\n── 4. Training Configuration ──")
    important_keys = [
        'model', 'data', 'epochs', 'patience', 'batch', 'imgsz', 'optimizer',
        'lr0', 'lrf', 'momentum', 'weight_decay', 'warmup_epochs',
        'box', 'cls', 'dfl', 'mosaic', 'mixup', 'augment', 'device',
        'single_cls', 'cache', 'workers', 'pretrained', 'amp',
        'close_mosaic', 'erasing', 'auto_augment',
    ]
    for k in important_keys:
        if k in train_args:
            print(f"  {k:20s}: {train_args[k]}")

    # 5. Training data path
    print("\n── 5. Training Data ──")
    print(f"  data.yaml path: {train_args.get('data', 'N/A')}")

    # 6. Epoch info
    print("\n── 6. Training Progress ──")
    if model.ckpt:
        print(f"  Best epoch     : {model.ckpt.get('epoch', 'N/A')}")
        print(f"  Total epochs   : {train_args.get('epochs', 'N/A')}")

    # 7. Evaluation metrics (if stored in checkpoint)
    print("\n── 7. Evaluation Metrics ──")
    if model.ckpt:
        # Check for metrics in checkpoint
        for key in ['best_fitness', 'fitness', 'metrics']:
            if key in model.ckpt:
                val = model.ckpt[key]
                if isinstance(val, torch.Tensor):
                    val = val.item() if val.numel() == 1 else val.tolist()
                print(f"  {key}: {val}")

        # Check for training results
        if 'train_metrics' in model.ckpt:
            print(f"  train_metrics: {model.ckpt['train_metrics']}")
        if 'val_metrics' in model.ckpt:
            print(f"  val_metrics: {model.ckpt['val_metrics']}")

        # Print all top-level keys in checkpoint
        print(f"\n  Checkpoint keys: {list(model.ckpt.keys())}")

    # 8. Full training args dump
    print("\n── 8. Full Training Args (raw) ──")
    print(json.dumps(train_args, indent=2, default=str))

    # 9. Model size
    pt_size = Path("best.pt").stat().st_size
    print(f"\n── 9. Model File ──")
    print(f"  File size: {pt_size / 1024 / 1024:.2f} MB")
    param_count = sum(p.numel() for p in model.model.parameters())
    print(f"  Parameters: {param_count:,}")
    print(f"  Device: {next(model.model.parameters()).device}")


if __name__ == "__main__":
    main()
