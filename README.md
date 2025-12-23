# banana_cnn

Klasifikasi kondisi/kematangan pisang berbasis CNN sederhana (PyTorch) untuk 4 kelas: `unripe`, `ripe`, `overripe`, `rotten`.

## Struktur dataset
Repo ini memakai format `ImageFolder`:

```
data/
  train/
    overripe/
    ripe/
    rotten/
    unripe/
  val/
    overripe/
    ripe/
    rotten/
    unripe/
  test/
    overripe/
    ripe/
    rotten/
    unripe/
```

Catatan: secara default folder `data/` tidak ikut ke-commit (lihat `.gitignore`).

## Setup

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

Output:
- Model checkpoint: `models/banana_cnn_best.pt`
- Confusion matrix (val): `outputs/confusion_matrix.png`

Catatan: file checkpoint `models/*.pt` di-ignore oleh `.gitignore` (hapus aturan itu kalau ingin commit model).

## Evaluate (val + test)

```bash
python evaluate.py
```

Output:
- `outputs/metrics_val_test.txt`
- `outputs/confusion_matrix_val.png`
- `outputs/confusion_matrix_test.png`

## Predict (1 gambar)

```bash
python predict.py path/to/image.jpg
```

Keluaran:
- Prediksi label
- Probabilitas per kelas
