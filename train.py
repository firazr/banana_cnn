import os, itertools
from pathlib import Path
from pyexpat import model
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm

# ===== Config =====
DATA_DIR = Path("data")
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR = Path("outputs"); OUTPUT_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-3
IMG_SIZE = 224
NUM_WORKERS = 2

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== Model =====
class SmallCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),            # 16x112x112
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),            # 32x56x56
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),            # 64x28x28
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*28*28, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 3)  # default 3 kelas; akan di-override saat runtime
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ===== Utils =====
def get_dataloaders(img_size=IMG_SIZE):
    train_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tfms)
    val_ds   = datasets.ImageFolder(VAL_DIR,   transform=val_tfms)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    return train_loader, val_loader, train_ds.classes

def evaluate(model, loader, criterion):
    model.eval()
    y_true, y_pred = [], []
    loss_sum, n = 0.0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            loss_sum += loss.item() * images.size(0)
            n += images.size(0)
            preds = logits.argmax(1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    avg_loss = loss_sum / max(n, 1)
    acc = (np.array(y_true) == np.array(y_pred)).mean() if n > 0 else 0.0
    return avg_loss, acc, np.array(y_true), np.array(y_pred)

def save_confusion_matrix(y_true, y_pred, class_names, path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5,4))
    ax.imshow(cm, interpolation='nearest')
    ax.set_title('Confusion Matrix')
    ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names)
    for i, j in itertools.product(range(len(class_names)), range(len(class_names))):
        ax.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)

# ===== Main Train =====
def main():
    print("Device:", device)
    train_loader, val_loader, class_names = get_dataloaders()
    num_classes = len(class_names)
    print("Classes:", class_names)

    model = SmallCNN(num_classes=num_classes).to(device)
    # update output layer jika jumlah kelas ≠ num_classes
    # Find the last nn.Linear in model.classifier (safer than assuming index positions)
    last_linear_idx = None
    for idx, module in enumerate(model.classifier):
        if isinstance(module, nn.Linear):
            last_linear_idx = idx

    if last_linear_idx is not None:
        last_linear = model.classifier[last_linear_idx]
        if last_linear.out_features != num_classes:
            in_f = last_linear.in_features
            model.classifier[last_linear_idx] = nn.Linear(in_f, num_classes).to(device)
    else:
        # fallback: append a classifier layer if none found
        model.classifier.add_module("out_linear", nn.Linear(128, num_classes).to(device))

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0
    last_y_true, last_y_pred = None, None

    for epoch in range(1, EPOCHS+1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        val_loss, val_acc, y_true, y_pred = evaluate(model, val_loader, criterion)
        last_y_true, last_y_pred = y_true, y_pred
        print(f"[VAL] loss={val_loss:.4f} acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = MODEL_DIR / "banana_cnn_best.pt"
            torch.save({
                "model_state": model.state_dict(),
                "class_names": class_names,
                "img_size": IMG_SIZE,
                "mean": mean, "std": std
            }, save_path)
            print("Saved:", save_path)

    if last_y_true is not None:
        report = classification_report(last_y_true, last_y_pred, target_names=class_names, digits=4)
        print("\nClassification Report:\n", report)
        cm_path = OUTPUT_DIR / "confusion_matrix.png"
        save_confusion_matrix(last_y_true, last_y_pred, class_names, cm_path)
        print("Saved:", cm_path)

if __name__ == "__main__":
    main()
