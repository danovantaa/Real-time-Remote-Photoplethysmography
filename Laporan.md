# Remote Photoplethysmography (rPPG) – Real-time Heart Rate Monitoring

**Contactless Heart Rate Estimation using MediaPipe & POS Method**

---

## 1. Deskripsi Project

Project ini bertujuan untuk membangun sistem pengukuran detak jantung tanpa kontak (remote PPG / rPPG) menggunakan webcam secara real-time. Sistem memanfaatkan perubahan warna halus pada kulit wajah akibat aktivitas kardiovaskular, kemudian mengekstrak sinyal tersebut menjadi estimasi **BPM (Beats Per Minute)**.

---

## 2. Fitur Utama Sistem

### 2.1 Deteksi Wajah

- Menggunakan **468 landmark wajah**.
- Mengambil 3 ROI utama:
  - Forehead
  - Left Cheek
  - Right Cheek
- ROI berbasis landmark menghasilkan sinyal lebih stabil dibanding bounding-box biasa.

### 2.2 Ekstraksi Sinyal (RGB Spatial Averaging)

- Mengambil rata-rata nilai **R, G, B** dari seluruh ROI.
- **Green channel** digunakan sebagai sinyal utama karena paling sensitif terhadap perubahan aliran darah.

### 2.3 POS Algorithm (Plane-Orthogonal-to-Skin)

Metode POS digunakan untuk:

- Menghilangkan noise pencahayaan
- Memisahkan sinyal jantung dari sinyal non-fisiologis
- Menstabilkan sinyal saat terdapat sedikit gerakan wajah

### 2.4 Filtering & BPM Estimation

- Menggunakan **Butterworth Bandpass 0.9–2.4 Hz** (54–144 BPM).
- Estimasi BPM menggunakan **peak detection** setelah filtering.

### 2.5 Real-time Visualization

- Live webcam feed
- Grafik sinyal rPPG (pyqtgraph)
- BPM update setiap 3 detik
- Status monitoring & durasi capture

---

## 3. Struktur File

```
project/
├── main.py                 # main program
├── gui.py                  # GUI + Webcam + Plotting + Control logic
├── signal_preprocessing.py # POS method, filtering, BPM estimation
└── utils.py                # ROI extraction, face mesh helpers
```

Arsitektur modular memisahkan:

- antarmuka,
- pemrosesan sinyal,
- fungsi utilitas.

## 4. Alur Pemrosesan

```
Kamera (Webcam Frames)
    ↓
Deteksi Wajah (MediaPipe FaceMesh)
    ↓
ROI Extraction (Pipi kanan, pipi kiri, dahi)
    ↓
RGB Spatial Averaging
    ↓
POS Method (Sinyal PPG contactless)
    ↓
Bandpass Filter (0.9–2.4 Hz)
    ↓
Peak Detection
    ↓
Estimasi BPM
    ↓
Visualisasi Real-time (GUI)
```

---

## 5. Aspek Pembeda dari Demo Kelas

Berikut fitur tambahan dan perbedaan signifikan dari demo rPPG di kelas:

### 5.1 Menggunakan MediaPipe FaceMesh

- Project ini menggunakan **468 landmark**, memungkinkan ROI lebih presisi dan stabil.

### 5.2 Multi-ROI (3 area wajah)

Project ini menggunakan:

- Forehead
- Left cheek
- Right cheek

### 5.3 Implementasi POS Algorithm

Project ini memakai:

- Blind source separation
- Projection matrix POS
- Adaptive weighting

### 5.4 GUI (PyQt5 + Pyqtgraph)

Demo kelas:

- Tampilan sederhana
- Grafik menggunakan matplotlib (kurang real-time)

Project ini:

- Real-time graph yang smooth
- BPM card
- Status monitoring
- Timer capture
- Layout responsif

### 5.5 Penyimpanan Data RGB ke CSV

- Seluruh data RGB disimpan otomatis di:

## 6. Cara Menjalankan

Install dependency:

```python
pip install opencv-python mediapipe numpy scipy pyqt5 pyqtgraph
```

Jalankan aplikasi:

```python
python main.py
```

## 7. Kesimpulan

Project ini berhasil mengimplementasikan sistem rPPG real-time yang:

- bekerja tanpa kontak fisik
- mendukung deteksi multi-ROI
- menggunakan metode POS yang lebih stabil,
- memiliki GUI responsif
- menghasilkan estimasi BPM secara konsisten.
