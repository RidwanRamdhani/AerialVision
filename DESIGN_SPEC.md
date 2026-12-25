# Design Spec — AerialVision Dashboard

Spesifikasi UI hasil refine mengacu pada referensi
[Dribbble: Dashboard for payment and business analytics (Outcrowd)](https://dribbble.com/shots/26446179-Dashboard-for-payment-and-business-analytics).
Prinsip inti: **tipografi sebagai hierarki utama, warna sebagai informasi (bukan dekorasi), kepadatan data tinggi, satu focal point per layar.**

Status: **DIEKSEKUSI (v1) — dikoreksi oleh `DESIGN_SPECv2.md`; implementasi akhir di `app.py` mengikuti v2.**

---

## 1. Masalah yang diperbaiki (de-slop list)

| # | Yang dihapus/diubah | Alasan |
|---|---|---|
| 1 | Emoji di semua UI (⬇️ 📷 ✦ ℹ️) | Instant "AI tell"; pakai teks/ikon stroke saja |
| 2 | Ikon dalam kotak rounded berwarna (`kpi-ico`) | Signature AI slop; referensi nyaris tanpa ikon |
| 3 | Chip warna (biru/hijau/pink/amber) di kartu KPI | Rainbow dekoratif tanpa makna data |
| 4 | 4 kartu KPI seragam ber-border | Ganti **stat row tipografi** tanpa kotak (pola referensi) |
| 5 | Sub-caption redundan di tiap angka | Maksimal SATU baris konteks per angka |
| 6 | Kartu "Temuan Utama" versi tile | Ganti **list rows** dengan dot penanda data |
| 7 | Footer "Tubes Visi Komputer · …" | Filler; hapus |
| 8 | Max-width 1360 di tengah | Full-width edge-to-edge seperti app |
| 9 | Radius seragam 24px di semua komponen | Hanya 2 nilai radius (lihat tokens) |
| 10 | Hover kartu ber-shadow | Hover cukup border berubah, tanpa bloom |
| 11 | `st.dataframe` (tampak spreadsheet) | Ganti **tabel HTML custom** (§6.5) |
| 12 | Hero paragraph 2 kalimat | Jadi 1 baris 13px |

---

## 2. Design tokens

### 2.1 Warna

| Token | Nilai | Pemakaian |
|---|---|---|
| `canvas` | `#F1F1F2` | Background halaman |
| `surface` | `#FFFFFF` | Kartu, navbar |
| `ink` | `#232E32` | Judul, angka statistik, teks utama |
| `body` | `#3F3F46` | Teks isi |
| `muted` | `#8A8F94` | Micro-label, hint |
| `hairline` | `#E7E7EA` | Border 1px, divider, grid chart |
| `accent` | `#1B47DB` | **Hanya**: state aktif, link/aksi, 1 seri chart, momen highlight |
| `accent-soft` | `#6997E4` · `#C7D7F5` | Tint seri chart saja (bukan chrome UI) |
| `data-pink` | `#EC4899` | Seri Precision (chart/sparkline saja) |
| `data-green` | `#22C55E` | Seri Recall (chart/sparkline saja) |
| `gradient-hero` | `linear-gradient(135deg, #F6CDB9, #EBD5E6 34%, #B9CDF3 66%, #1B47DB 125%)` | **Satu-satunya** elemen gradien: kartu Highlight |

**Aturan warna:** aksen `#1B47DB` muncul **maksimal 3 titik** per layar. Warna pink/hijau hanya boleh ada di dalam chart & sparkline. Tidak ada warna pada label/chip/badge.

### 2.2 Tipografi

Font: Inter (fallback Segoe UI / system). Skala **tertutup 6 ukuran** — tidak boleh ada ukuran lain:

| Token | Ukuran | Weight | Style | Pemakaian |
|---|---|---|---|---|
| `micro` | 11px | 700 | UPPERCASE, letter-spacing 0.08em, `muted` | Label stat, header tabel, label kontrol |
| `body` | 13px | 400/500 | normal, `body` | Teks isi, list, tombol |
| `label` | 13px | 600 | normal, `ink` | Nama file, nilai kontrol |
| `title` | 15px | 700 | -0.01em, `ink` | Judul kartu |
| `section` | 20px | 800 | -0.02em, `ink` | Judul section |
| `stat` | 32px (mobile 26px) | 800 | -0.03em, `ink`, tabular-nums | Angka statistik |
| `stat-hero` | 84px (mobile 56px) | 800 | -0.04em, putih, tabular-nums | Angka kartu Highlight |

Unit ditulis inline kecil di samping angka: `102.5` + `FPS` (12px/600, `muted`). Konteks angka maksimal 1 baris 12px `muted` **di bawah** angka.

### 2.3 Spacing, radius, border

- Spacing basis 4px: `8` (dalam komponen) · `16` (antar kartu) · `24` (antar section) · padding kartu `20px`.
- Radius hanya 2 nilai: `16px` (kartu) · `999px` (pill/tombol). Input kecil `10px`.
- Border: selalu `1px solid #E7E7EA`. Tanpa shadow, **kecuali 2 tempat**: kartu Highlight (`0 14px 30px rgba(27,71,219,.12)`) dan navbar sticky (`0 8px 24px rgba(35,46,50,.06)`).
- Hover kartu/row: border → `#D6DBE4`, tanpa perubahan shadow.

### 2.4 Ikon

Default: **tanpa ikon**. Ikon hanya boleh: (a) glyph kamera/upload 16px stroke 1.5 `currentColor` di dalam kontrol sumber gambar, (b) dot 6px berwarna data sebagai penanda list. Tidak ada ikon di angka/judul/kartu.

---

## 3. Layout shell

### 3.1 Desktop (≥1024px) — full width

```
┌────────────────────────────────────────────────────────────────┐
│ NAVBAR 56px sticky: [◉ AerialVision]   [Exp2|Exp3|Exp4|Exp5]   [CPU] │
├────────────────────────────────────────────────────────────────┤
│ TOOLBAR 48px: CONF ——●—— 0.25   IOU ——●—— 0.45   [Bandingkan ◻] │
├────────────────────────────────────────────────────────────────┤
│  Deteksi Manusia Aerial                    [Upload | Kamera]   │  ← 1 baris sub 13px
│ ┌────────────────────────────────────────────────────────────┐ │
│ │  DROPZONE / KAMERA (span 12)                               │ │
│ └────────────────────────────────────────────────────────────┘ │
│  STAT ROW: MODEL 4 │ MAP 0.625 │ F1 0.926 │ 102.5 FPS          │  ← tanpa kotak
│ ┌───────────────────────────────┐ ┌──────────────────────────┐ │
│ │ CHART PERBANDINGAN (span 8)   │ │ HIGHLIGHT (span 4)       │ │  ← satu-satunya gradien
│ └───────────────────────────────┘ └──────────────────────────┘ │
│ ┌───────────────────────────────┐ ┌──────────────────────────┐ │
│ │ RIWAYAT TRAINING (span 8)     │ │ TEMUAN (span 4, list)    │ │
│ └───────────────────────────────┘ └──────────────────────────┘ │
│ ┌────────────────────────────────────────────────────────────┐ │
│ │ TABEL METRIK (span 12, custom HTML)                        │ │
│ └────────────────────────────────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────┘
```

- Grid 12 kolom, gap 16px, padding kiri-kanan 32px. Tanpa `max-width` tengah.
- Navbar kiri: brand mark 28px + wordmark; tengah-kanan: **pill nav model** (segmented, aktif = pill charcoal); kanan: chip device (plain, hairline).
- Toolbar: dua slider compact (label micro + nilai kanan) + switch bandingkan. Semua inline 48px.

### 3.2 Mobile (<768px)

- Navbar jadi 2 baris: baris 1 brand + chip device; baris 2 pill nav model **horizontal scroll**.
- Toolbar masuk ke collapsible "Pengaturan" (chevron) — default tertutup.
- Stat row → grid 2×2 dengan divider hairline.
- Semua kartu span 12 (stack), gap 12.
- Tanpa horizontal overflow (verify `scrollWidth == clientWidth`).

---

## 4. Komponen — anatomi & state

### 4.1 Stat row (pengganti kartu KPI)

```
MODEL TERSEDIDA          MAP@50:95 TERBAIK       F1 TERBAIK            KECEPATAN
      4                        0.625                 0.926                102.5 FPS
4 varian · YOLOv8s      Exp2 · fine-tuned      Exp2 · fine-tuned     data evaluasi
```

- Struktur per stat: `micro` label → `stat` angka (+unit 12px) → 1 baris konteks 12px `muted`.
- Antar stat: divider `1px #E7E7EA` tinggi penuh (desktop) / horizontal (mobile 2×2).
- **Tanpa** border kartu, background, ikon, chip.
- Untuk halaman hasil: MANUSIA TERDETEKSI · WAKTU INFERENSI · CONF RATA-RATA · CONF MAKS.

### 4.2 Kartu dasar

`radius 16 · border 1px hairline · bg surface · padding 20`.
Header kartu: `title` kiri + elemen kanan (hint micro / legend / pill kecil plain). Tanpa ikon titik tiga.

### 4.3 Chart card

- Bar: base `#C7D7F5`, seri utama `#1B47DB`, `#6997E4`; rounded top 4px; **tanpa** domain line; gridline dotted `#E7E7EA`; label sumbu `micro` tanpa uppercase.
- Legend: dot 8px + 13px, di kanan atas header kartu (bukan di dalam canvas).
- Tooltip: pill putih, radius 999, shadow ringan, 12px tabular.
- Line chart training: strokeWidth 2.5, warna `data-pink`/`data-green`/`accent`, interpolate monotone.

### 4.4 Kartu Highlight (satu-satunya gradien)

- `gradient-hero`, radius 16, padding 24.
- Isi: chip kaca "HIGHLIGHT" (11px) → `stat-hero` angka → caption ≤2 baris 13px putih → sparkline putih 38px (mAP@50 model terbaik).
- Tinggi menyamai chart card di sebelahnya.

### 4.5 Temuan (list rows, bukan kartu)

- Row: dot 6px (warna data seri terkait) + teks 13px (judul bold inline) + padding vertikal 10px + separator hairline.
- Hover: bg `#FAFAFB`.

### 4.6 Tabel custom HTML (pengganti `st.dataframe`)

- Header: `micro`, hairline bawah, sticky saat scroll.
- Sel: 13px; **numerik rata kanan tabular-nums**; teks rata kiri; row height 40px; separator hairline horizontal saja.
- Hover row: bg `#FAFAFB`. Tanpa zebra.
- Container: max-height 420px scroll, radius 16 dengan border.
- Varian ringkas (halaman hasil): kolom No · Conf · BBox (`x,y → x,y` satu sel).

### 4.7 Segmented control (sumber gambar & nav model)

- Container: `#F4F4F5`, radius 999, padding 4.
- Item: pill radius 999, 13px/600, `body`; aktif: bg `ink`, teks putih; hover non-aktif: bg `#EBEBEC`.
- Focus ring: 2px `#C7D7F5`.

### 4.8 Slider compact (toolbar)

- Label `micro` kiri, nilai `label` kanan (contoh: `CONFIDENCE — 0.25`).
- Track 4px `#E7E7EA`, fill `accent`, thumb 16px putih border 2px `ink`.
- Lebar 220px per slider.

### 4.9 Dropzone / kamera

- Dropzone: dashed 1.5px `#D4D4D8`, radius 16, bg `#FAFAFB`, teks tengah 13px "Tarik & lepas gambar — atau telusuri"; hover: border `#6997E4`.
- Setelah memilih file: chip nama file + thumbnail 56px rounded 10.
- Mode kamera: frame kamera dengan radius 16; catatan 12px `muted` 1 baris.

### 4.10 Tombol

- Primary: pill `ink`, teks putih 13px/700, hover `#31414A` ("Unduh gambar").
- Secondary: pill putih hairline, hover border+teks `accent` ("Unduh CSV").
- Text-link: 13px/600 `accent` underline on hover. Tanpa ikon/emoji.

### 4.11 Halaman hasil (single model)

- Urutan: caption sumber (1 baris) → stat row → grid: **kartu anotasi span 8** (image + tombol aksi kanan-bawah) · **kartu detail span 4** (tabel ringkas + collapsible profil dengan pasangan micro-label/nilai).

### 4.12 Mode banding

- Tabel ringkasan custom (4 row) → grid 2×2 kartu gambar (span 6); header kartu = nama model `title` + `n deteksi · ms` sebagai hint micro.

### 4.13 State

- **Kosong (belum ada gambar):** dropzone + 1 baris hint. Tanpa ilustrasi.
- **Loading inferensi:** teks status 13px "Menjalankan Exp2…" + skeleton bar `#E7E7EA` pada area hasil (pulse opacity).
- **Nol deteksi:** stat tetap tampil `0`; pesan 1 baris 13px `muted` "Tidak ada deteksi pada ambang 0.25 — turunkan confidence".

---

## 5. Microcopy rules

- Bahasa Indonesia, sentence case, tanpa emoji, tanpa "·" berlebihan (maks 1 pemisah per baris).
- Label stat ≤ 2 kata (contoh: `CONF RATA-RATA`, bukan "Rata-rata confidence").
- Setiap angka maksimal 1 baris konteks. Tidak mengulang info yang sudah ada di label.

---

## 6. Rencana implementasi (Streamlit) & risiko

| Fase | Isi | Risiko |
|---|---|---|
| **1** | CSS overhaul + stat row + temuan list + tabel HTML custom + copy pass + full-width | Rendah — semua `st.markdown`/CSS; interaksi tidak berubah |
| **2** | Hapus sidebar → navbar pill custom (bind `st.session_state["model_key"]`) + toolbar slider compact + dropzone/hasil upload custom | Sedang — perlu wiring state & uji ulang semua interaksi (AppTest + Playwright) |
| **3** | Image compare slider (asli vs anotasi), skeleton loading, tooltip custom chart | Sedang |

Catatan teknis:
- Tabel custom = kehilangan sort/search bawaan `st.dataframe` (data kecil, acceptable).
- Slider Streamlit hanya bisa direstyle terbatas (via data-testid + CSS var); kalau hasil kurang, fase 2 ganti dengan `st.slider` yang sudah compact atau custom input.
- Navbar pill memakai `st.segmented_control` horizontal + `session_state`; rerun otomatis.

---

## 7. Acceptance checklist

- [ ] Nol emoji di UI; nol ikon-berkotak; nol chip warna.
- [ ] Warna `accent` muncul ≤ 3 titik per layar; pink/hijau hanya di chart.
- [ ] Stat row tanpa kotak; setiap angka hanya 1 baris konteks.
- [ ] Hanya 6 ukuran font; semua angka tabular-nums.
- [ ] Hanya 2 radius (16 / 999); shadow hanya di 2 tempat.
- [ ] Layout full-width; tanpa footer filler.
- [ ] Semua tabel custom HTML (bukan `st.dataframe`).
- [ ] Mobile 390px: tanpa overflow, stat 2×2, nav pill scroll horizontal.
- [ ] AppTest lolos: ganti model, ganti sumber, toggle banding, upload → hasil.
- [ ] Playwright: tanpa console error.
