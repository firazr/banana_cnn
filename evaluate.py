from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train import SmallCNN, save_confusion_matrix


def evaluate_split(model: nn.Module, criterion: nn.Module, data_dir: Path, split: str, tfms, batch_size: int = 32):
    ds = datasets.ImageFolder(data_dir / split, transform=tfms)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    y_true: list[int] = []
    y_pred: list[int] = []
    loss_sum, n = 0.0, 0

    model.eval()
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss = criterion(logits, y)
            loss_sum += float(loss.item()) * x.size(0)
            n += x.size(0)
            y_true.extend(y.cpu().numpy().tolist())
            y_pred.extend(logits.argmax(1).cpu().numpy().tolist())

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    avg_loss = float(loss_sum / max(n, 1))
    acc = float((y_true_arr == y_pred_arr).mean()) if n else 0.0

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=ds.classes,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr)

    return {
        "split": split,
        "n": int(n),
        "classes": ds.classes,
        "loss": avg_loss,
        "acc": acc,
        "report": report,
        "cm": cm,
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
    }


def main():
    root = Path(".")
    data_dir = root / "data"
    model_path = root / "models" / "banana_cnn_best.pt"
    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True)

    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}. Run train.py first.")

    ckpt = torch.load(model_path, map_location="cpu")
    class_names = ckpt["class_names"]
    img_size = ckpt["img_size"]
    mean, std = ckpt["mean"], ckpt["std"]

    model = SmallCNN(num_classes=len(class_names))
    model.classifier[-1] = nn.Linear(128, len(class_names))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    criterion = nn.CrossEntropyLoss()

    tfms = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    results = []
    for split in ["val", "test"]:
        results.append(evaluate_split(model, criterion, data_dir, split, tfms))

    lines: list[str] = []
    lines.append(f"Model: {model_path}")
    lines.append(f"Classes (from checkpoint): {class_names}")
    lines.append("")

    for r in results:
        lines.append(f"=== {r['split'].upper()} ===")
        lines.append(f"N: {r['n']}")
        lines.append(f"Classes: {r['classes']}")
        lines.append(f"Loss: {r['loss']:.4f}")
        lines.append(f"Accuracy: {r['acc']:.4f}")
        lines.append("")
        lines.append("Classification Report:")
        lines.append(r["report"].rstrip())
        lines.append("")
        lines.append("Confusion Matrix (rows=true, cols=pred):")
        lines.append(str(r["cm"]))
        lines.append("")

        cm_png = out_dir / f"confusion_matrix_{r['split']}.png"
        save_confusion_matrix(r["y_true"], r["y_pred"], r["classes"], cm_png)
        lines.append(f"Saved confusion matrix image: {cm_png}")
        lines.append("")

    metrics_path = out_dir / "metrics_val_test.txt"
    metrics_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
