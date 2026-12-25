# Design Spec v2: AerialVision

Referensi: "Dashboard for payment and business analytics" (Outcrowd), dibaca dari 5 gambar shot.
Ukuran di bawah adalah perkiraan visual pada lebar desain ±1440px, bukan data dari file desain asli.

## 1. Koreksi terhadap v1

| v1 | Di referensi | v2 |
|---|---|---|
| Angka weight 800 | Angka besar berbobot regular | 400–500 |
| Label uppercase berjarak | Sentence case, abu | Tanpa uppercase |
| Kartu putih, border abu, tanpa shadow | Kartu `#F8F8F8`, tepi putih, shadow lembut | Ikuti referensi |
| Stat row tanpa kotak | Setiap metrik ada di kartu | Bento card |
| Radius 16 | Kartu sangat membulat, kontrol kotak membulat | 22 / 12 |
| Aksen maks. 3 titik | Biru, hijau, pink dipakai bebas pada data | Warna bebas pada data, tidak pada teks/chrome |
| Gradien peach ke biru muda | Oranye, krem, biru, navy, berbutir | Gradien baru (§2) |
| Bar polos | Arsir diagonal, dot matrix, step line | Jadi ciri utama |

## 2. Token

**Warna:** app `#F2F2F2`, kartu `#F8F8F8`, kontrol `#EAEAEA`, teks `#0C0C0D`, abu `#77777A`, pudar `#B8B8BC`, nav aktif `#29282F`.
**Data:** biru `#1E5DEE`, hijau `#16A836`, pink `#F2378A`.
**Gradien insight:** `linear-gradient(200deg,#F29A6B 0%,#EFCE8E 22%,#2E63AF 55%,#13224F 100%)` + noise 6–8%.

**Font:** Geist (pilihan yang mirip, bukan hasil identifikasi), fallback Inter.

| Peran | Ukuran / weight |
|---|---|
| Judul halaman | 44 / 400 |
| Angka utama | 58 / 400 |
| Angka kartu | 44 / 500 |
| Angka insight | 68 / 300, putih |
| Judul kartu | 20 / 500 |
| Teks, nav, kontrol | 14 / 400 |
| Keterangan, sumbu | 12 / 400 |

Semua angka memakai `tabular-nums`.

**Bentuk:** radius kartu 22, kontrol 12, pill 999. Padding kartu 22, jarak antar kartu 14.
**Kedalaman:** kartu `border:1px solid #FFF; box-shadow:0 2px 10px rgba(0,0,0,.05)`. Tooltip dan badge `0 6px 16px rgba(0,0,0,.10)`.

## 3. Struktur

**Navbar:** logo kiri, menu `Deteksi · Evaluasi` (aktif = kotak gelap radius 12), chip device kanan.
**Baris judul:** judul besar kiri. Kanan: `[Exp2 ▾] dibandingkan [Exp3 ▾]`, meniru pemilih tanggal di referensi. Ini menggantikan nav 4 model dan switch banding.
Jangan meniru tombol `···`, search, notifikasi, atau avatar kalau tidak ada fungsinya.

### 3.1 Halaman Deteksi

```
| Gambar + bbox (8 kolom)                 | Manusia terdeteksi (4)     |
| [Upload|Kamera]  conf ●──  IoU ●──      | angka 58px                 |
|                                         | bar arsir: tinggi/sedang/  |
|                                         | rendah confidence          |
| Waktu inferensi (4) | Sebaran confidence, dot matrix (8)             |
```

Sebelum ada gambar, kartu kiri berisi dropzone penuh dan kartu lain tidak ditampilkan.

### 3.2 Halaman Evaluasi

```
| Perbandingan eksperimen (8)             | Model terpilih (4)         |
| 4 kolom Exp2–Exp5, angka di atas bar    | mAP@50:95 besar            |
| terpilih solid, lainnya arsir + pudar   | bar P (hijau pink biru)    |
| Riwayat training (4) | FPS + dot matrix (4) | Insight gradien (4)     |
| Tabel metrik (12)                                                    |
```

## 4. Komponen khas

- **Kolom eksperimen:** garis pemisah vertikal tipis; nama 12px dan angka 24px di atas bar. Kolom terpilih: teks hitam, latar gradien biru muda, bar solid. Lainnya: teks pudar, bar `repeating-linear-gradient(45deg,#1E5DEE 0 5px,#8FB2F7 5px 7px)`. Jangan pakai penghubung miring ala funnel, karena antar eksperimen bukan alur.
- **Tooltip:** pill berisi `mAP@50 · Precision · Recall`, dipisah garis tipis.
- **Progress bar:** tinggi 12, pill, arsir diagonal, track putih. Precision hijau, Recall pink, F1 biru.
- **Dot matrix:** kotak 9×9 radius 3, jarak 3; puncak warna penuh, lainnya 45%. Tiap kotak mewakili jumlah yang tetap dan dituliskan di keterangan.
- **Step line:** garis pink 3px, isi garis vertikal tipis, satu titik dan pill pada epoch terbaik.
- **Insight:** satu angka, satu kalimat tebal, satu kalimat penjelas. Teks putih hanya di area biru/navy; angka diletakkan di bagian bawah agar kontras.

## 5. Implementasi Streamlit

- Chart khas dibuat sebagai SVG/HTML dari Python. Uji dulu apakah `st.html` merender SVG dan `:hover` sesuai harapan.
- Urutan: (1) token dan kartu, (2) satu halaman Evaluasi statis untuk dinilai visualnya, (3) halaman Deteksi, (4) wiring state.
- Semua angka berasal dari data asli. Kalau tidak ada pembanding, badge delta disembunyikan.

## 6. Ceklis

- [ ] Tidak ada angka besar berbobot di atas 500 dan tidak ada label uppercase.
- [ ] Tiap halaman punya satu kartu dominan.
- [ ] Minimal tiga bentuk visual khas: arsir, dot matrix, step line.
- [ ] Teks putih di kartu insight berkontras minimal 4,5:1.
- [ ] Mobile 390px tanpa overflow.
