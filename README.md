# AerialVision — Deteksi Manusia dari Citra Aerial (YOLOv8s)

Tugas Besar Viskom: membandingkan empat resep training YOLOv8s untuk deteksi manusia
dari citra drone (satu kelas `human`) di dataset SARD. Hasilnya dirangkum dalam
dashboard Streamlit untuk melihat perbandingan metrik dan mencoba inferensi langsung.

## Hasil

Evaluasi di test split SARD, imgsz 640. Sumber angka: `Model V1/eval_outputs/`.

| Eksperimen | Konfigurasi | mAP@50 | mAP@50:95 | mAP@75 | Params | FPS |
|---|---|---|---|---|---|---|
| Exp1 | Pretrained COCO, tanpa fine-tune | 0.433 | 0.244 | 0.246 | 11.17 M | 84.2 |
| Exp2 | Fine-tuned (baseline) | 0.936 | 0.625 | 0.715 | 11.14 M | 102.5 |
| Exp3 | Ciccone: head P2 + PB-FPN | 0.922 | 0.618 | 0.725 | 10.72 M | 70.7 |
| Exp4 | Zhao: Proxy Visibility Loss | 0.927 | 0.624 | 0.723 | 11.14 M | 102.4 |
| Exp5 | Exp3 + Exp4 | 0.926 | 0.611 | 0.723 | 10.72 M | 66.9 |

Poin utama:

- Fine-tuning adalah faktor terbesar: mAP@50 naik dari 0.43 ke 0.94.
- Baseline Exp2 tetap terbaik sekaligus tercepat. Head P2 (Exp3) menaikkan mAP@75
  sedikit — konsisten dengan tujuannya untuk objek kecil — tapi 30% lebih lambat.
- Proxy Visibility Loss (Exp4) nyaris tidak mengubah apa pun: pada 150 GT kotak
  "round", tidak ada perbaikan recall yang signifikan vs baseline (McNemar p = 1.0).
- Kombinasi keduanya (Exp5) tidak saling menguatkan: paling lambat dan mAP@50:95
  terendah, meskipun FPPI-nya paling kecil (0.146 vs 0.153).

## Eksperimen

Konfigurasi training identik untuk semua eksperimen: 30 epoch, imgsz 640, batch 16,
patience 15, seed 42, satu GPU di Colab. Yang dibedakan satu variabel per eksperimen:

- **Exp2** — baseline: `yolov8s.pt` pretrained COCO di-fine-tune langsung.
- **Exp3** — arsitektur (adaptasi Ciccone): YAML custom dengan detection head ekstra
  di stride 4 (P2) untuk objek kecil + PB-FPN. 10.72 M params, 37.4 GFLOPs.
- **Exp4** — loss (Zhao): bobot IoU loss untuk GT "round" (aspect ratio 0.67–1.5)
  diturunkan ke 0.75, lewat subclass `BboxLoss` / `v8DetectionLoss` / `DetectionTrainer`.
- **Exp5** — kombinasi arsitektur Exp3 + loss Exp4.
- **Exp1** bukan eksperimen training, hanya evaluasi `yolov8s.pt` COCO (class
  `person`) sebagai batas bawah — tidak ada foldernya di repo.

Seluruh training, evaluasi, dan analisis (termasuk uji statistik Wilcoxon/McNemar dan
analisis per aspect ratio) ada di `Copy_of_Back_in_Black.ipynb`.

## Dataset

SARD (Search and Rescue Dataset) — Kaggle `nikolasgegenava/sard-search-and-rescue`,
citra drone untuk search-and-rescue, satu kelas `human`. Objeknya kecil dengan ukuran
dan aspect ratio yang bervariasi; itu alasan dua modifikasi yang diuji menyasar objek
kecil (head P2) dan bentuk kotak (loss berbasis aspect ratio).

## Menjalankan dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

Bobot model (`Model V1/Exp*/weights/best.pt`, ±22 MB per model) sudah ada di repo. Dua halaman:

- **Evaluasi** — perbandingan 6 model (V1 Exp2–Exp5 + V2 Model A/B): metrik, riwayat training dari `results.csv`, FPS.
- **Deteksi** — upload gambar atau kamera, slider confidence & IoU, bisa membandingkan
  dua model berdampingan.

Diuji dengan Streamlit 1.69 + ultralytics 8.4; device dipilih otomatis (CUDA kalau ada).

## Struktur

```
app.py                          # dashboard
Copy_of_Back_in_Black.ipynb     # training + evaluasi semua eksperimen (Colab)
Model V1/                       # artefak model V1
  Exp*/                         # bobot + artefak training (results.csv, kurva, confusion matrix)
  eval_outputs/                 # metrik test split + analisis size × aspect ratio
.streamlit/config.toml          # tema dashboard
```
