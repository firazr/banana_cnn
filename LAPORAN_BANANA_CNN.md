# Laporan Proyek Klasifikasi Kematangan Pisang Menggunakan CNN (banana_cnn)

**Nama Proyek:** `banana_cnn`  
**Tanggal:** 23 Desember 2025  
**Framework:** PyTorch  
**Sumber Dataset:** Kaggle – Banana Classification (Atritha Kar)  
Link: https://www.kaggle.com/datasets/atrithakar/banana-classification

---

## 1. Pendahuluan
Proyek ini membangun sistem klasifikasi citra pisang berdasarkan tingkat kematangan/kondisinya menggunakan **Convolutional Neural Network (CNN)**. CNN dipilih karena unggul dalam mengekstraksi fitur visual (tekstur, tepi, pola warna) secara otomatis, sehingga cocok untuk pengenalan objek dan klasifikasi gambar.

Tujuan utama:
- Melatih model CNN sederhana untuk mengklasifikasikan gambar pisang ke beberapa kelas.
- Menguji performa model pada data validasi dan data uji.
- Menyediakan skrip prediksi untuk satu gambar.

---

## 2. Dataset
Dataset yang digunakan berasal dari Kaggle (link di atas) dan di workspace proyek disusun dalam format **ImageFolder** (PyTorch):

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

Kelas (label) yang digunakan pada training dan evaluasi (diambil dari checkpoint model):
- `overripe`
- `ripe`
- `rotten`
- `unripe`

---

## 3. Preprocessing dan Augmentasi Data
Implementasi preprocessing berada di [train.py](train.py) (fungsi `get_dataloaders`).

### 3.1 Transformasi Training
Untuk data **train**, digunakan augmentasi agar model lebih robust:
- `Resize((224, 224))`
- `RandomHorizontalFlip()`
- `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)`
- `RandomRotation(10)`
- `ToTensor()` (mengubah gambar ke tensor dengan skala [0..1])
- `Normalize(mean, std)`

Normalisasi memakai mean/std ala ImageNet:
- mean = [0.485, 0.456, 0.406]
- std  = [0.229, 0.224, 0.225]

Rumus normalisasi per-channel:

$$x_{norm} = \frac{x - \mu}{\sigma}$$

### 3.2 Transformasi Validasi/Test
Untuk **val** dan **test** (tanpa augmentasi):
- `Resize((224, 224))`
- `ToTensor()`
- `Normalize(mean, std)`

---

## 4. Arsitektur CNN yang Dipakai
Model didefinisikan di [train.py](train.py) sebagai kelas `SmallCNN`.

### 4.1 Struktur Layer
**Blok fitur (feature extractor):**
1) `Conv2d(3 → 16, kernel=3, padding=1)`
2) `ReLU`
3) `MaxPool2d(2)`  → resolusi turun setengah

4) `Conv2d(16 → 32, kernel=3, padding=1)`
5) `ReLU`
6) `MaxPool2d(2)`

7) `Conv2d(32 → 64, kernel=3, padding=1)`
8) `ReLU`
9) `MaxPool2d(2)`

**Klasifier:**
- `Flatten()`
- `Linear(64×28×28 → 128)`
- `ReLU`
- `Dropout(p=0.3)`
- `Linear(128 → num_classes)`

Catatan penting: pada kode, layer output awalnya ditulis `Linear(128 → 3)`, namun saat runtime **otomatis diubah** agar sesuai jumlah kelas dataset (di dataset ini menjadi 4 kelas). Mekanisme ini dilakukan di bagian `main()` pada [train.py](train.py).

### 4.2 Alur Dimensi (Contoh Input 224×224)
Input: citra RGB ukuran 224×224 → bentuk tensor `3×224×224`.

- Setelah conv1 (padding=1, kernel=3, stride=1): ukuran tetap 224×224 → `16×224×224`
- Setelah maxpool1 (kernel=2, stride=2): `16×112×112`
- Setelah conv2: `32×112×112`
- Setelah maxpool2: `32×56×56`
- Setelah conv3: `64×56×56`
- Setelah maxpool3: `64×28×28`
- Flatten: `64×28×28 = 50176` fitur
- FC1: 50176 → 128
- FC2: 128 → 4 (logits)

---

## 5. Penjelasan Operasi-Operasi CNN
Bagian ini menjelaskan operasi yang digunakan model.

### 5.1 Konvolusi 2D (Conv2D)
Konvolusi men-scan kernel (filter) di atas citra/feature map untuk menghasilkan fitur seperti tepi, tekstur, dan pola.

Untuk 1 channel (sederhana), output pada posisi (i, j):

$$y[i,j] = \sum_{u=0}^{k-1}\sum_{v=0}^{k-1} x[i+u, j+v] \cdot w[u,v] + b$$

Pada kasus Conv2D multi-channel (seperti RGB), konvolusi dilakukan per-channel lalu dijumlahkan:

$$y[i,j] = \sum_{c=1}^{C}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} x_c[i+u, j+v] \cdot w_c[u,v] + b$$

Parameter penting:
- `kernel_size=3`: kernel 3×3
- `padding=1`: menjaga ukuran feature map tetap sama
- `out_channels`: jumlah filter (misal 16, 32, 64)

### 5.2 Fungsi Aktivasi ReLU
ReLU memperkenalkan non-linearitas:

$$\mathrm{ReLU}(z) = \max(0, z)$$

Efek: nilai negatif menjadi 0, nilai positif tetap.

### 5.3 Max Pooling
MaxPool2d(2) mengambil nilai maksimum pada jendela 2×2 (umumnya stride 2) untuk mereduksi dimensi dan membuat fitur lebih tahan terhadap pergeseran kecil.

Jika patch 2×2 adalah:

$$\begin{bmatrix} a & b \\ c & d \end{bmatrix}$$

maka output pooling:

$$\max(a,b,c,d)$$

### 5.4 Flatten dan Fully Connected (Linear)
`Flatten()` mengubah tensor fitur menjadi vektor 1D.

Layer linear:

$$\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$$

Di proyek ini:
- $\mathbf{x}$ berdimensi 50176 (dari 64×28×28)
- output FC1 berdimensi 128

### 5.5 Softmax (Saat Prediksi)
Pada [predict.py](predict.py), logits diubah menjadi probabilitas dengan softmax:

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$

Di mana $z_i$ adalah logit kelas ke-$i$ dan $K$ jumlah kelas.

### 5.6 Loss: Cross Entropy
Training menggunakan `nn.CrossEntropyLoss()`, yang secara konsep menggabungkan **LogSoftmax + Negative Log Likelihood**.

Untuk satu sampel dengan label benar $y$:

$$\mathcal{L} = -\log(p_y)$$

Jika $p_y$ (probabilitas kelas benar) tinggi, loss kecil.

---

## 6. Perhitungan Manual (Contoh yang Dipakai di CNN)
Bagian ini memberi contoh hitungan manual untuk memahami operasi yang benar-benar terjadi.

> Catatan: angka-angka di bawah adalah contoh sederhana agar mudah dihitung manual. Pada model asli, operasi sama persis tetapi dimensinya jauh lebih besar.

### 6.1 Contoh Konvolusi 2D (Kernel 3×3)
Misal kita punya patch input 3×3 (1 channel) dan kernel 3×3:

Patch input $X$:

$$\begin{bmatrix}
1 & 2 & 0 \\
0 & 1 & 3 \\
2 & 1 & 1
\end{bmatrix}$$

Kernel $W$:

$$\begin{bmatrix}
1 & 0 & -1 \\
1 & 0 & -1 \\
1 & 0 & -1
\end{bmatrix}$$

Bias $b = 0$.

Maka output satu titik:

$$\begin{aligned}
y &= (1\cdot1) + (2\cdot0) + (0\cdot-1) \\
  &\quad + (0\cdot1) + (1\cdot0) + (3\cdot-1) \\
  &\quad + (2\cdot1) + (1\cdot0) + (1\cdot-1) + 0 \\
  &= 1 + 0 + 0 + 0 + 0 - 3 + 2 + 0 - 1 \\
  &= -1
\end{aligned}$$

Lalu melewati ReLU:

$$\mathrm{ReLU}(-1) = 0$$

### 6.2 Contoh Max Pooling 2×2
Misal feature map kecil:

$$\begin{bmatrix}
1 & 5 \\
3 & 2
\end{bmatrix}$$

MaxPool(2×2) menghasilkan:

$$\max(1,5,3,2)=5$$

### 6.3 Contoh Perhitungan Linear (Fully Connected)
Misal vektor input $\mathbf{x} = [x_1, x_2, x_3] = [2, -1, 0.5]$.

Bobot dan bias untuk 1 neuron:
- $\mathbf{w} = [0.1, 0.4, -0.2]$
- $b = 0.3$

Output:

$$y = 0.1\cdot2 + 0.4\cdot(-1) + (-0.2)\cdot0.5 + 0.3$$

$$y = 0.2 - 0.4 - 0.1 + 0.3 = 0.0$$

Jika pakai ReLU setelahnya:

$$\mathrm{ReLU}(0.0)=0.0$$

### 6.4 Contoh Softmax dan Cross-Entropy
Misal logits untuk 4 kelas:

$$\mathbf{z} = [2.0, 1.0, 0.1, -1.0]$$

Hitung $e^{z}$:
- $e^{2.0}=7.389$
- $e^{1.0}=2.718$
- $e^{0.1}=1.105$
- $e^{-1.0}=0.368$

Jumlah: $S = 7.389 + 2.718 + 1.105 + 0.368 = 11.580$.

Probabilitas kelas pertama:

$$p_1 = 7.389/11.580 = 0.638$$

Jika label benar adalah kelas 1, maka loss cross-entropy:

$$\mathcal{L} = -\log(0.638) \approx 0.450$$

---

## 7. Konfigurasi Training dan Evaluasi
Berdasarkan konfigurasi di [train.py](train.py):
- Input size: 224×224
- Batch size: 32
- Epoch: 10
- Optimizer: Adam
- Learning rate: 1e-3
- Loss: CrossEntropyLoss
- Device: GPU jika tersedia, jika tidak CPU

Evaluasi:
- Akurasi dihitung sebagai proporsi prediksi benar.
- Laporan detail menggunakan `classification_report` (precision, recall, f1-score).
- Confusion matrix disimpan sebagai gambar di folder `outputs/`.

---

## 8. Hasil Training dan Evaluasi (Dicantumkan di Akhir)
Bagian ini berisi hasil evaluasi dari model terbaik yang tersimpan di `models/banana_cnn_best.pt`.

Sumber hasil: file [outputs/metrics_val_test.txt](outputs/metrics_val_test.txt) yang dihasilkan dari menjalankan `evaluate.py`.

### 8.1 Hasil pada Validation Set (VAL)
- Jumlah data (N): **1123**
- Loss: **0.1237**
- Accuracy: **0.9688**

Ringkasan metrik per kelas (precision / recall / f1):
- overripe: 0.9692 / 0.9607 / 0.9649
- ripe:     0.9679 / 0.9794 / 0.9736
- rotten:   0.9763 / 0.9562 / 0.9661
- unripe:   0.9538 / 0.9880 / 0.9706

Confusion matrix (VAL) tersimpan di: [outputs/confusion_matrix_val.png](outputs/confusion_matrix_val.png)

### 8.2 Hasil pada Test Set (TEST)
- Jumlah data (N): **563**
- Loss: **0.1141**
- Accuracy: **0.9645**

Ringkasan metrik per kelas (precision / recall / f1):
- overripe: 0.9391 / 0.9558 / 0.9474
- ripe:     0.9506 / 1.0000 / 0.9747
- rotten:   0.9886 / 0.9301 / 0.9584
- unripe:   0.9730 / 0.9818 / 0.9774

Confusion matrix (TEST) tersimpan di: [outputs/confusion_matrix_test.png](outputs/confusion_matrix_test.png)

---

## 9. Kesimpulan
- Model `SmallCNN` (3 blok Conv-ReLU-MaxPool + 2 FC) mampu mencapai akurasi tinggi pada dataset ini.
- Augmentasi (flip, jitter, rotasi kecil) membantu generalisasi.
- Performa test (accuracy 0.9645) mendekati performa val (0.9688), menandakan model tidak terlalu overfit pada pembagian data yang digunakan.

---

## 10. Cara Menjalankan (Opsional, untuk lampiran)
Training:
- Jalankan: `python train.py`

Evaluasi val+test (membuat file metrik):
- Jalankan: `python evaluate.py`

Prediksi 1 gambar:
- Jalankan: `python predict.py path/ke/gambar.jpg`

---

## Referensi
- Dataset Kaggle: https://www.kaggle.com/datasets/atrithakar/banana-classification
- Dokumentasi PyTorch: https://pytorch.org/docs/stable/index.html
