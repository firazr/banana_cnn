import sys
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from train import SmallCNN  # aman karena train.py pakai guard __main__

MODEL_PATH = Path("models/banana_cnn_best.pt")

def load_model():
    assert MODEL_PATH.exists(), "Model belum ada. Jalankan: python train.py"
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    class_names = ckpt["class_names"]
    img_size = ckpt["img_size"]
    mean, std = ckpt["mean"], ckpt["std"]

    model = SmallCNN(num_classes=len(class_names))
    model.classifier[-1] = torch.nn.Linear(128, len(class_names))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return model, class_names, tfms

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py path/to/image.jpg")
        return
    img_path = Path(sys.argv[1])
    assert img_path.exists(), f"File tidak ditemukan: {img_path}"

    model, class_names, tfms = load_model()
    img = Image.open(img_path).convert("RGB")
    x = tfms(img).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

    pred_idx = probs.argmax()
    print("Pred:", class_names[pred_idx])
    print("Probs:", {c: float(p) for c, p in zip(class_names, probs)})

if __name__ == "__main__":
    main()
