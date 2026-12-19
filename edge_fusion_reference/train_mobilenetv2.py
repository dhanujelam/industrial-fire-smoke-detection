"""
MobileNet-V2 Fire & Smoke Classifier Training Template (ONNX Export)
-------------------------------------------------------------------
Reference transfer-learning script designed to complement the YOLOv11
detector when deploying lightweight frame/ROI hazard classification on
Raspberry Pi + Axelera Metis M.2 accelerator toolchains.

Usage:
  python train_mobilenetv2.py --data-dir path/to/dataset --epochs 15 --export-onnx
"""

from __future__ import annotations

import argparse
import pathlib


def build_and_train(data_dir: pathlib.Path, epochs: int, img_size: int, batch_size: int, export_onnx: bool) -> None:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, models, transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tf_train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(data_dir / "train", transform=tf_train)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=tf_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for param in model.features[:-3].parameters():
        param.requires_grad = False
    model.classifier[1] = nn.Linear(model.last_channel, len(train_ds.classes))
    model = model.to(device)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += labels.size(0)
        print(f"Epoch {epoch:02d}/{epochs} | loss={total_loss / max(1, len(train_loader)):.4f} | val_acc={correct / max(1, total):.3f}")

    out_dir = pathlib.Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": train_ds.classes}, out_dir / "mobilenetv2_hazard.pt")

    if export_onnx:
        dummy = torch.randn(1, 3, img_size, img_size, device=device)
        onnx_path = out_dir / "mobilenetv2_hazard.onnx"
        torch.onnx.export(
            model,
            dummy,
            onnx_path,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=13,
        )
        print(f"[export] Saved ONNX model -> {onnx_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=pathlib.Path, required=True, help="Folder containing train/ and val/ subdirs")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--export-onnx", action="store_true")
    args = p.parse_args()
    build_and_train(args.data_dir, args.epochs, args.img_size, args.batch_size, args.export_onnx)


if __name__ == "__main__":
    main()
