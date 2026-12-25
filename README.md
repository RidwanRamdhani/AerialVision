# AerialVision — Deteksi Manusia Aerial (YOLOv8s)

Aplikasi Streamlit untuk inferensi dan evaluasi 4 model YOLOv8s (1 kelas `human`,
citra aerial/drone). Desain mengikuti `DESIGN_SPEC.md` + `DESIGN_SPECv2.md`
(gaya dashboard analytics light-mode: kartu `#F8F8F8` bershadow lembut, tipografi
Geist/Inter ringan, arsir diagonal, dot matrix, step line, kartu insight gradien).

## Cara menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`.

Mode headless / background:

```bash
streamlit run app.py --server.port 8501 --server.headless true
```

## Dokumentasi Streamlit

### Versi & dependensi
- Diuji dengan **Streamlit 1.69.0** + **ultralytics 8.4.254** (PyTorch CPU build).
- `requirements.txt` meminta `streamlit>=1.69` karena aplikasi memakai
  `st.segmented_control` (`required`, `width`), `st.container(key=...)`
  (menghasilkan class `.st-key-*`), `width="stretch"` pada `st.image` /
  `st.download_button`, serta CSS yang menempel ke `data-testid` DOM Streamlit 1.69.
- Library lain: `ultralytics` (YOLOv8), `torch`, `opencv-python`, `numpy`, `pandas`,
  `Pillow` — semuanya terpasang otomatis sebagai dependensi ultralytics/streamlit.

### Arsitektur `app.py`
```
main()
 ├─ st.set_page_config(page_title="AerialVision", layout="wide")
 ├─ st.markdown(CSS, unsafe_allow_html=True)          # seluruh tema via CSS
 ├─ st.container(key="navbar")                        # navbar fixed: brand + menu + CPU chip
 ├─ render_title_row("Deteksi" | "Evaluasi")          # judul + 2 selectbox model/pembanding
 ├─ render_evaluation(a_key, comp_key)                 # halaman Evaluasi (default)
 │   ├─ experiment_columns_html()                      # bar eksperimen + tooltip hover
 │   ├─ selected_model_card_html()                     # mAP besar + progress bar arsir
 │   ├─ training_card_html() → step_line_svg()         # step line pink dari results.csv
 │   ├─ fps_card_html() → fps_dot_matrix_html()        # dot matrix 9×9
 │   ├─ insight_card_html()                            # kartu gradien + noise
 │   └─ metrics_table_html() → html_table()            # tabel HTML custom 11 kolom
 └─ render_detection(a_key, comp_key)                  # halaman Deteksi
     ├─ render_controls() → segmented Upload/Kamera + slider conf & IoU
     ├─ render_picker()   → st.file_uploader / st.camera_input
     ├─ run_inference()   → YOLO(...).predict(...) → annotated RGB + DataFrame + ms
     ├─ confidence_buckets_html()                      # bar arsir tinggi/sedang/rendah
     ├─ detections_table_html()                        # tabel detail ringkas
     └─ confidence_matrix_html()                       # dot matrix sebaran confidence
```
Semua komponen visual khas (bar arsir, dot matrix, step line, tooltip hover,
tabel, kartu gradien) dibangun sebagai string **HTML/CSS/SVG dari Python** lalu
dirender lewat `st.markdown(..., unsafe_allow_html=True)` — tidak memakai Altair/Vega.

### Widget Streamlit & key

| Widget / API | Key | Fungsi |
|---|---|---|
| `st.segmented_control` | `page` | Navigasi halaman `Deteksi` / `Evaluasi` (default `Evaluasi`, `required=True`) |
| `st.selectbox` | `sel_a` | Model utama (Exp2–Exp5) |
| `st.selectbox` | `sel_b` | Model pembanding; opsi `none` ditampilkan sebagai "Tanpa pembanding" |
| `st.segmented_control` | `source_mode` | Sumber gambar `Upload` / `Kamera` |
| `st.slider` | `conf` | Confidence threshold 0.05–0.95 step 0.05 (default 0.25) |
| `st.slider` | `iou` | IoU threshold NMS 0.10–0.90 step 0.05 (default 0.45) |
| `st.file_uploader` | otomatis | Upload gambar JPG/JPEG/PNG |
| `st.camera_input` | `camera_shot` | Ambil foto dari kamera browser |
| `st.download_button` | otomatis | `type="primary"` → Unduh gambar/PNG; `type="secondary"` → Unduh CSV / model pembanding |
| `st.container(border=True)` | — | Kartu ber-border (gaya kartu v2) |
| `st.container(key="navbar")` | `navbar` | Navbar fixed; class CSS `.st-key-navbar` |
| `st.image(..., width="stretch")` | — | Menampilkan gambar anotasi |
| `st.rerun()` | — | Transisi layout Deteksi (lihat di bawah) |

### Session state

| Key | Tipe | Keterangan |
|---|---|---|
| `page`, `sel_a`, `sel_b`, `source_mode`, `conf`, `iou`, `camera_shot` | widget state | Disimpan otomatis oleh Streamlit berdasarkan `key` |
| `_det_active` | `bool` | Flag internal layout halaman Deteksi |

Alur `_det_active` di `render_detection()`:
1. **False** → kartu "Sumber gambar" full-width berisi kontrol + dropzone/kamera
   (kartu hasil tidak ditampilkan). Jika `image` didapat → set `True` + `st.rerun()`.
2. **True** → layout 2 kolom (kartu anotasi span 8 + kartu hasil span 4, lalu baris
   Waktu inferensi + Sebaran confidence). Jika gambar dihapus/diganti sumber dan
   `image is None` → set `False` + `st.rerun()` kembali ke dropzone penuh.

### Caching
- `@st.cache_resource load_model(weights_path)` — objek `YOLO` di-cache per path bobot
  (model tidak di-load ulang tiap interaksi).
- `@st.cache_data load_training_history(model_key)` — membaca dan mem-parse
  `results.csv` tiap folder eksperimen untuk step line.

### Tema & CSS
- `.streamlit/config.toml`: `primaryColor=#1E5DEE`, `backgroundColor=#F2F2F2`,
  `secondaryBackgroundColor=#F8F8F8`, `textColor=#0C0C0D`, `gatherUsageStats=false`.
- Token warna/tipografi ada di blok `CSS` dalam `app.py` (root vars `--app`, `--card`,
  `--blue`, `--pink`, `--green`, dst.). Font **Geist** + fallback **Inter** dimuat via
  `@import` Google Fonts (butuh internet; tanpa internet jatuh ke Segoe UI/system).
- Selector DOM Streamlit 1.69 yang dipakai CSS (rapuh jika Streamlit di-upgrade —
  cek ulang setelah upgrade):
  - `[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]` → kartu bordered
  - `.st-key-navbar` → navbar fixed full-width
  - `[data-testid="stButtonGroup"] button[data-variant="segmented_control"]` + `[aria-checked="true"]`
  - `[data-testid="stSelectbox"] div[role="group"]`, `[data-testid="stSlider"]`
  - `[data-testid="stFileUploaderDropzone"]`, `[data-testid="stFileUploader"]`
  - `[data-testid="stHorizontalBlock"]` / `[data-testid="stColumn"]`
  - `[data-testid="stMarkdownContainer"]` (reset `margin-bottom: 0`), `[data-testid="stIconMaterial"]`
  - `.stDownloadButton > button[kind="primary" | "secondary"]`
- Responsif: breakpoint `1024px` dan `768px`, plus `@media (hover: none)` untuk
  mematikan tooltip hover di perangkat sentuh. Karena navbar `position: fixed`,
  `.block-container` diberi `padding-top: 74px` (desktop) / `114px` (mobile).

### Sumber data
- Metadata model (`MODELS` di `app.py`): nilai Precision/Recall/F1/mAP/FPPI/FNR/FPS/params
  dari `eval_outputs/metrics_ultralytics_val.csv` dan
  `eval_outputs/metrics_comprehensive_overall.csv`; bobot dari `<Exp>/weights/best.pt`.
- Grafik step line: `metrics/mAP50(B)` per epoch dari `<Exp>/results.csv`.
- Inferensi: `best.pt` via Ultralytics `YOLO.predict(source=image, conf, iou,
  device=DEVICE, verbose=False)`; `result.plot()` dikonversi BGR→RGB untuk `st.image`.
- Device dipilih otomatis: `"0"` jika `torch.cuda.is_available()`, selain itu `"cpu"`.

### Menambah model baru
1. Salin folder hasil training (berisi `weights/best.pt` dan opsional `results.csv`).
2. Tambahkan entry baru di dict `MODELS` (`short`, `short_label`, `label`, `desc`,
   `weights`, dan metrik `params_m`, `fps`, `p`, `r`, `f1`, `map50`, `map75`,
   `map50_95`, `fppi`, `fnr`).
3. Halaman Evaluasi & Deteksi otomatis membacanya. Catatan: grid "Perbandingan
   eksperimen" di-desain untuk 4 kolom (`grid-template-columns: repeat(4, ...)` di
   CSS `.exp-grid`); tambah/jadikan 5 kolom bila perlu.

### Troubleshooting
- **Port 8501 terpakai**: cari prosesnya (`Get-NetTCPConnection -LocalPort 8501`
  di PowerShell) lalu hentikan PID-nya, atau jalankan dengan `--server.port 8502`.
- **Kamera tidak muncul**: `st.camera_input` hanya jalan di `localhost` atau HTTPS
  (bukan HTTP via IP LAN), dan butuh izin kamera dari browser.
- **Tampilan/CSS tidak berubah setelah edit**: lakukan hard refresh browser
  (`Ctrl+F5`) atau restart server Streamlit.
- **Font berubah jadi Segoe UI**: koneksi ke Google Fonts gagal/offline — fallback
  memang disengaja, layout tetap aman.
- **Error API Streamlit saat `pip install` versi lain**: pastikan
  `python -m pip show streamlit` menunjukkan `1.69.x` (lihat bagian Versi & dependensi).
- **Pengujian**: interaksi diuji headless dengan `streamlit.testing.v1.AppTest`
  (ganti model/pembanding, pindah halaman, Upload ↔ Kamera) dan Playwright pada
  viewport desktop 1440px serta mobile 390px (tanpa horizontal overflow).

## Halaman

### Evaluasi (default)
- **Perbandingan eksperimen** — 4 kolom Exp2–Exp5 (mAP@50:95 di atas bar). Kolom
  terpilih solid + latar biru muda; lainnya arsir diagonal dan pudar. Hover kolom
  memunculkan tooltip pill berisi `mAP@50 · Precision · Recall`.
- **Model terpilih** — angka mAP@50:95 besar + progress bar arsir Precision (hijau),
  Recall (pink), F1 (biru). Bila pembanding dipilih, badge delta muncul.
- **Riwayat training** — step line pink (mAP@50 per epoch dari `results.csv`),
  garis vertikal tipis, titik + pill pada epoch terbaik.
- **Kecepatan** — angka FPS + dot matrix 9×9 (1 kotak = 1,5 FPS).
- **Highlight** — kartu gradien oranye→biru→navy dengan noise, angka mAP@50:95
  model terbaik, satu kalimat tebal, satu kalimat penjelas.
- **Tabel metrik** — tabel HTML custom 11 kolom; baris model terpilih disorot.

### Deteksi
- Baris judul kanan berisi dua pemilih: `[model] dibandingkan [pembanding]`.
  Pilih "Tanpa pembanding" untuk mode satu model.
- Sebelum ada gambar: hanya kartu sumber gambar (dropzone penuh + Upload/Kamera +
  slider Confidence & IoU) yang ditampilkan.
- Setelah ada gambar: kartu **Anotasi** (span 8) + kartu **Manusia terdeteksi**
  (angka 58px, bar arsir tinggi/sedang/rendah confidence, tabel detail) + baris
  **Waktu inferensi** dan **Sebaran confidence** (dot matrix 9×9).
- Mode banding: dua gambar anotasi berdampingan, badge delta jumlah deteksi dan
  waktu inferensi, serta dua dot matrix sebaran confidence.

## Model

| Opsi | Folder bobot | Keterangan |
|---|---|---|
| Exp2 · Fine-tuned | `Exp2_Finetuned_Pretrained/weights/best.pt` | YOLOv8s pretrained COCO di-fine-tune (terbaik & tercepat) |
| Exp3 · P2-PBFPN | `Exp3_Ciccone_P2_PBFPN/weights/best.pt` | YOLOv8s modifikasi: head P2 + PB-FPN |
| Exp4 · ProxyVis Loss | `Exp4_Zhao_ProxyVis_TL/weights/best.pt` | YOLOv8s + Proxy Visibility Loss (Zhao) |
| Exp5 · Ciccone+Zhao | `Exp5_Ciccone_Zhao_TL/weights/best.pt` | P2-PBFPN + Proxy Visibility Loss |

Semua berbasis **YOLOv8s Ultralytics** (pretrained COCO `yolov8s.pt`, 11.14M params),
dilatih di `Copy_of_Back_in_Black.ipynb` pada dataset Kaggle
`nikolasgegenava/sard-search-and-rescue` (1 kelas `human`).

## Catatan

- Tidak ada sidebar; navigasi memakai navbar tetap (fixed) `Deteksi · Evaluasi`.
- Kamera browser (`st.camera_input`) butuh `localhost` atau HTTPS.
- Model mendeteksi satu kelas `human` dari sudut pandang atas/drone.
- Inferensi memakai PyTorch CPU build.
- Metrik model bersumber dari `eval_outputs/metrics_ultralytics_val.csv` dan
  `eval_outputs/metrics_comprehensive_overall.csv`; grafik training dari
  `results.csv` tiap folder eksperimen.
