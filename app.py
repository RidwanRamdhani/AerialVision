"""AerialVision — dashboard deteksi manusia (citra aerial) dengan YOLOv8s.

Tema mengikuti DESIGN_SPEC.md + DESIGN_SPECv2.md:
light-mode, kartu #F8F8F8 ber-shadow lembut, tipografi ringan (Geist/Inter),
visual khas arsir diagonal, dot matrix, step line, dan kartu insight gradien.
Jalankan:
    streamlit run app.py
"""

from io import BytesIO
import math
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_V1_ROOT = BASE_DIR / "Model V1"
MODEL_V2_ROOT = BASE_DIR / "Model V2"
DEVICE = "0" if torch.cuda.is_available() else "cpu"
DEVICE_LABEL = "CUDA GPU" if DEVICE != "cpu" else "CPU"

DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45

MODELS = {
    "Exp2_Finetuned_Pretrained": {
        "short": "Exp2",
        "short_label": "Exp2 · Fine-tuned",
        "label": "Exp2 · Fine-tuned Pretrained",
        "desc": "YOLOv8s pretrained COCO di-fine-tune ke data. Baseline terbaik & tercepat.",
        "weights": MODEL_V1_ROOT / "Exp2_Finetuned_Pretrained" / "weights" / "best.pt",
        "run_dir": MODEL_V1_ROOT / "Exp2_Finetuned_Pretrained",
        "params_m": 11.14,
        "fps": 102.5,
        "p": 0.9657,
        "r": 0.8893,
        "f1": 0.9259,
        "map50": 0.9363,
        "map75": 0.7149,
        "map50_95": 0.6253,
        "fppi": 0.1526,
        "fnr": 0.0833,
    },
    "Exp3_Ciccone_P2_PBFPN": {
        "short": "Exp3",
        "short_label": "Exp3 · P2-PBFPN",
        "label": "Exp3 · Ciccone P2-PBFPN",
        "desc": "Arsitektur modifikasi (tambah head P2 + PBFPN) untuk objek kecil. Lebih lambat, AP@75 sedikit lebih tinggi.",
        "weights": MODEL_V1_ROOT / "Exp3_Ciccone_P2_PBFPN" / "weights" / "best.pt",
        "run_dir": MODEL_V1_ROOT / "Exp3_Ciccone_P2_PBFPN",
        "params_m": 10.72,
        "fps": 70.7,
        "p": 0.9401,
        "r": 0.8580,
        "f1": 0.8972,
        "map50": 0.9223,
        "map75": 0.7248,
        "map50_95": 0.6178,
        "fppi": 0.1702,
        "fnr": 0.1025,
    },
    "Exp4_Zhao_ProxyVis_TL": {
        "short": "Exp4",
        "short_label": "Exp4 · ProxyVis Loss",
        "label": "Exp4 · Zhao ProxyVis Loss",
        "desc": "YOLOv8s + Proxy Visibility Loss (Zhao): bobot loss IoU diturunkan ke 0.75 untuk kotak 'round' (AR 0.67–1.5). Akurasi & kecepatan mirip Exp2.",
        "weights": MODEL_V1_ROOT / "Exp4_Zhao_ProxyVis_TL" / "weights" / "best.pt",
        "run_dir": MODEL_V1_ROOT / "Exp4_Zhao_ProxyVis_TL",
        "params_m": 11.14,
        "fps": 102.4,
        "p": 0.9560,
        "r": 0.8825,
        "f1": 0.9178,
        "map50": 0.9268,
        "map75": 0.7230,
        "map50_95": 0.6236,
        "fppi": 0.1719,
        "fnr": 0.1025,
    },
    "Exp5_Ciccone_Zhao_TL": {
        "short": "Exp5",
        "short_label": "Exp5 · Ciccone+Zhao",
        "label": "Exp5 · Ciccone + Zhao (Loss)",
        "desc": "Kombinasi arsitektur Ciccone P2-PBFPN + Proxy Visibility Loss (Zhao). FPPI terendah, tapi paling lambat.",
        "weights": MODEL_V1_ROOT / "Exp5_Ciccone_Zhao_TL" / "weights" / "best.pt",
        "run_dir": MODEL_V1_ROOT / "Exp5_Ciccone_Zhao_TL",
        "params_m": 10.72,
        "fps": 66.9,
        "p": 0.9224,
        "r": 0.8772,
        "f1": 0.8993,
        "map50": 0.9262,
        "map75": 0.7228,
        "map50_95": 0.6105,
        "fppi": 0.1456,
        "fnr": 0.0997,
    },
    "ModelA_Stage2_Mixed": {
        "short": "Model A",
        "short_label": "Model A · 2-Stage",
        "label": "Model A · V2 Plain 2-Stage",
        "desc": "YOLOv8s plain, 2-stage fine-tuning: C2A clean lalu Mixed Replay SARD + C2A. Kuat di C2A/tiny object, SARD lebih rendah dari V1.",
        "weights": MODEL_V2_ROOT / "ModelA_Stage2_Mixed" / "weights" / "best.pt",
        "run_dir": MODEL_V2_ROOT / "ModelA_Stage2_Mixed",
        "params_m": 11.14,
        "fps": 93.7,
        "p": 0.8262,
        "r": 0.7145,
        "f1": 0.7663,
        "map50": 0.7829,
        "map75": 0.3986,
        "map50_95": 0.4187,
        "fppi": 0.1930,
        "fnr": 0.2855,
    },
    "ModelB_Stage2_Mixed": {
        "short": "Model B",
        "short_label": "Model B · 2-Stage",
        "label": "Model B · V2 Ciccone-Zhao 2-Stage",
        "desc": "YOLOv8s P2-PB-FPN + Zhao loss, 2-stage: Stage 1 pose-guided (C2A), Stage 2 AR-proxy (Mixed Replay SARD + C2A). Terbaik di C2A, paling rendah di SARD.",
        "weights": MODEL_V2_ROOT / "ModelB_Stage2_Mixed" / "weights" / "best.pt",
        "run_dir": MODEL_V2_ROOT / "ModelB_Stage2_Mixed",
        "params_m": 10.72,
        "fps": 69.7,
        "p": 0.7592,
        "r": 0.6503,
        "f1": 0.7005,
        "map50": 0.7196,
        "map75": 0.2966,
        "map50_95": 0.3464,
        "fppi": 0.2649,
        "fnr": 0.3497,
    },
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500;600&family=Inter:wght@400;500&display=swap');

:root {
    --app: #F2F2F2;
    --card: #F8F8F8;
    --control: #EAEAEA;
    --ink: #0C0C0D;
    --gray: #77777A;
    --faded: #B8B8BC;
    --nav-active: #29282F;
    --line: #E7E7EA;
    --blue: #1E5DEE;
    --blue-light: #8FB2F7;
    --green: #16A836;
    --green-light: #8FD9A4;
    --pink: #F2378A;
    --pink-light: #F9A8CC;
    --r-card: 22px;
    --r-ctrl: 12px;
    --shadow-card: 0 2px 10px rgba(0, 0, 0, .05);
    --shadow-pop: 0 6px 16px rgba(0, 0, 0, .10);
}

html, body { font-family: 'Geist', 'Inter', 'Segoe UI', system-ui, sans-serif !important; }
.stApp, .stApp button, .stApp input, .stApp textarea, .stApp select,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMarkdownContainer"] *,
.stApp [data-testid="stWidgetLabel"] *, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp span {
    font-family: 'Geist', 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
.stApp [data-testid="stIconMaterial"], .stApp span[translate="no"] {
    font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}
.stApp [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.stApp { background: var(--app); -webkit-font-smoothing: antialiased; }

[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stMainMenu"] { display: none !important; }

.block-container {
    max-width: 100% !important;
    padding: 74px 32px 40px 32px !important;
}
[data-testid="stVerticalBlock"] { gap: 14px; }
[data-testid="stHorizontalBlock"] { gap: 14px !important; }

/* ---------- Navbar ---------- */
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"].st-key-navbar {
    position: fixed !important; top: 0 !important; left: 0 !important; right: 0 !important;
    width: 100% !important; max-width: none !important;
    background: rgba(242, 242, 242, 0.94) !important;
    backdrop-filter: blur(10px);
    border: none !important; border-radius: 0 !important;
    box-shadow: 0 8px 24px rgba(35, 46, 50, .06) !important;
    padding: 9px 32px !important; margin: 0 !important;
    z-index: 900; gap: 0 !important;
}
.st-key-navbar [data-testid="stHorizontalBlock"] { gap: 12px !important; align-items: center; }
.st-key-navbar [data-testid="stButtonGroup"] [role="radiogroup"] {
    width: auto !important; margin: 0 !important;
}
.st-key-navbar .brand, .st-key-navbar .nav-right { min-height: 42px; }
.st-key-navbar .brand { align-items: center; }
.st-key-navbar .nav-right { display: flex; justify-content: flex-end; align-items: center; }
.chip-plain {
    display: inline-flex; align-items: center; padding: 6px 12px; border-radius: 999px;
    border: 1px solid #E4E4E6; background: var(--card); font-size: 12px; color: var(--gray);
    white-space: nowrap; line-height: 1.2;
}
.brand {
    display: flex; align-items: center; gap: 9px; font-size: 15px; font-weight: 500;
    color: var(--ink); letter-spacing: -0.01em; white-space: nowrap;
}
.brand-mark {
    width: 28px; height: 28px; border-radius: 8px;
    background: linear-gradient(135deg, #F9B16E 0%, #F17B2C 100%);
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}

/* ---------- Titles & controls row ---------- */
.page-title {
    font-size: 44px; font-weight: 400; letter-spacing: -0.02em;
    line-height: 1.05; color: var(--ink);
}
.cmp-word { font-size: 14px; color: var(--gray); text-align: center; padding-bottom: 10px; white-space: nowrap; }

/* ---------- Cards ---------- */
.card {
    background: var(--card); border: 1px solid #FFFFFF; border-radius: var(--r-card);
    padding: 22px; box-shadow: var(--shadow-card); position: relative;
    box-sizing: border-box;
}
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {
    background: var(--card) !important; border: 1px solid #FFFFFF !important;
    border-radius: var(--r-card) !important; padding: 22px !important;
    box-shadow: var(--shadow-card) !important; gap: 12px !important;
}
.card-head {
    display: flex; justify-content: space-between; align-items: baseline;
    gap: 12px; margin-bottom: 14px; flex-wrap: wrap;
}
[data-testid="stLayoutWrapper"] .card-head { margin-bottom: 0; }
.card-title {
    font-size: 20px; font-weight: 500; letter-spacing: -0.01em;
    color: var(--ink); line-height: 1.25;
}
.card-sub { font-size: 12px; color: var(--gray); white-space: nowrap; }
.caption { font-size: 12px; color: var(--gray); line-height: 1.5; }
.hint-line { font-size: 12px; color: var(--gray); line-height: 1.5; }
.unit { font-size: 12px; font-weight: 400; color: var(--gray); }
.big-num {
    font-size: 58px; font-weight: 400; letter-spacing: -0.02em;
    line-height: 1; color: var(--ink); font-variant-numeric: tabular-nums;
}
.num44 {
    font-size: 44px; font-weight: 500; letter-spacing: -0.02em;
    line-height: 1.05; color: var(--ink); font-variant-numeric: tabular-nums;
}
.big-num, .num44, .exp-val, .insight-num, .mrow-val, .delta, .tbl td.num, .dm-k b,
.dm-line, .mnum { font-variant-numeric: tabular-nums; }

/* ---------- Segmented control ---------- */
[data-testid="stButtonGroup"] [role="radiogroup"] {
    display: flex !important; gap: 4px !important; background: var(--control) !important;
    padding: 4px !important; border-radius: var(--r-ctrl) !important; box-sizing: border-box;
}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] {
    flex: 1 1 auto !important; border: none !important; border-radius: 9px !important;
    background: transparent !important; color: #3F3F46 !important;
    font-weight: 400 !important; min-height: 34px; padding: 5px 14px !important;
    box-shadow: none !important; transition: background .15s ease;
}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] p {
    font-size: 14px !important; font-weight: 400 !important; color: #3F3F46 !important;
}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"]:hover {
    background: rgba(255, 255, 255, 0.6) !important;
}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] {
    background: var(--nav-active) !important; color: #FFFFFF !important;
}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] p {
    color: #FFFFFF !important; font-weight: 500 !important;
}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"]:focus-visible {
    outline: 2px solid var(--blue-light) !important; outline-offset: 1px;
}

/* ---------- Selectbox ---------- */
[data-testid="stSelectbox"] div[role="group"] {
    background: var(--control) !important; border: 1px solid transparent !important;
    border-radius: var(--r-ctrl) !important; min-height: 40px;
}
[data-testid="stSelectbox"] div[role="group"]:hover { border-color: #D6D6DA !important; }
[data-testid="stSelectbox"] input {
    font-size: 14px !important; font-weight: 400 !important; color: var(--ink) !important;
}
[data-testid="stSelectbox"] [data-testid="stWidgetLabel"] { display: none !important; }

/* ---------- Sliders ---------- */
[data-testid="stSlider"] { padding-top: 0 !important; }
[data-testid="stSlider"] [data-testid="stWidgetLabel"] p {
    font-size: 12px !important; color: var(--gray) !important; font-weight: 400 !important;
}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
    font-size: 12px !important; color: var(--ink) !important;
}
[data-testid="stSlider"] [role="slider"] {
    background: #FFFFFF !important; border: 2px solid var(--nav-active) !important;
}

/* ---------- File uploader / camera ---------- */
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] {
    background: var(--app) !important; border: 1.5px dashed #C9C9CD !important;
    border-radius: var(--r-ctrl) !important; padding: 26px 18px !important;
    transition: border-color .15s ease;
}
[data-testid="stFileUploaderDropzone"] {
    display: flex !important; flex-direction: column !important;
    align-items: center !important; justify-content: center !important;
    gap: 10px !important; min-height: 140px; text-align: center;
}
[data-testid="stFileUploaderDropzoneInstructions"] { text-align: center; }
[data-testid="stFileUploader"] section:hover { border-color: var(--blue-light) !important; }
[data-testid="stFileUploader"] [data-testid="stWidgetLabel"] p {
    font-size: 14px !important; color: var(--gray) !important; font-weight: 400 !important;
}
[data-testid="stFileUploader"] button {
    border-radius: 999px !important; border: 1px solid var(--line) !important;
    background: #FFFFFF !important; color: var(--ink) !important; font-size: 14px !important;
}
[data-testid="stFileUploader"] small { font-size: 12px !important; color: var(--faded) !important; }
[data-testid="stImage"] img { border-radius: var(--r-ctrl); display: block; }
[data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img { border-radius: var(--r-ctrl); }

/* ---------- Buttons ---------- */
.stDownloadButton > button {
    border-radius: 999px !important; font-size: 14px !important; font-weight: 500 !important;
    padding: 0.5rem 1.1rem !important; transition: all .15s ease; min-height: 40px;
}
.stDownloadButton > button[kind="primary"] {
    background: var(--ink) !important; border: 1px solid var(--ink) !important; color: #FFFFFF !important;
}
.stDownloadButton > button[kind="primary"]:hover { background: #2A2A2E !important; border-color: #2A2A2E !important; }
.stDownloadButton > button[kind="secondary"] {
    background: #FFFFFF !important; border: 1px solid var(--line) !important; color: var(--ink) !important;
}
.stDownloadButton > button[kind="secondary"]:hover { border-color: var(--blue) !important; color: var(--blue) !important; }

/* ---------- Experiment columns ---------- */
.exp-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); align-items: stretch; }
.exp-col {
    position: relative; padding: 14px 12px 0 12px; border-left: 1px solid var(--line);
    display: flex; flex-direction: column; align-items: center; min-width: 0;
}
.exp-col:first-child { border-left: none; }
.exp-col.selected {
    background: linear-gradient(180deg, #E3EDFF 0%, rgba(227, 237, 255, 0) 82%);
    border-left-color: transparent; border-radius: 12px 12px 0 0;
}
.exp-col.selected + .exp-col { border-left-color: transparent; }
.exp-name { font-size: 12px; color: var(--gray); margin-bottom: 8px; text-align: center; }
.exp-mini { display: none; }
.exp-val { font-size: 24px; font-weight: 500; color: var(--ink); line-height: 1; margin-bottom: 14px; }
.exp-col:not(.selected) .exp-name, .exp-col:not(.selected) .exp-val { color: var(--faded); }
.exp-bar-wrap { height: 190px; width: 100%; display: flex; align-items: flex-end; justify-content: center; }
.exp-bar { width: 44px; border-radius: 8px 8px 0 0; min-height: 4px; }
.exp-col.selected .exp-bar { background: var(--blue); }
.exp-col:not(.selected) .exp-bar {
    background: repeating-linear-gradient(45deg, #1E5DEE 0 5px, #8FB2F7 5px 7px);
}
.exp-col .tip {
    position: absolute; top: 104px; left: 50%;
    transform: translate(-50%, 6px);
    display: flex; align-items: center; gap: 8px; white-space: nowrap;
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 999px;
    padding: 7px 12px; font-size: 12px; color: var(--gray);
    box-shadow: var(--shadow-pop); opacity: 0; pointer-events: none;
    transition: opacity .15s ease, transform .15s ease; z-index: 30;
}
.exp-col .tip b { color: var(--ink); font-weight: 500; margin-left: 3px; }
.exp-col .tip i { width: 1px; height: 12px; background: var(--line); display: inline-block; }
.exp-col:hover .tip { opacity: 1; transform: translate(-50%, 0); }

/* ---------- Selected model card ---------- */
.mcap { font-size: 12px; color: var(--gray); }
.mnum {
    font-size: 58px; font-weight: 400; letter-spacing: -0.02em; line-height: 1.05;
    color: var(--ink); margin: 2px 0 18px 0; display: flex; align-items: center; gap: 8px;
}
.mrow { margin-bottom: 14px; }
.mrow:last-child { margin-bottom: 0; }
.mrow-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; gap: 8px; }
.mrow-name { font-size: 12px; color: var(--gray); }
.mrow-val { font-size: 12px; color: var(--ink); display: inline-flex; align-items: center; gap: 6px; }
.pbar { height: 12px; border-radius: 999px; background: #FFFFFF; overflow: hidden; }
.pbar-fill { height: 100%; border-radius: 999px; min-width: 4px; }
.delta {
    display: inline-flex; align-items: center; padding: 3px 8px; border-radius: 999px;
    background: #FFFFFF; box-shadow: var(--shadow-pop); font-size: 12px; color: var(--ink);
    font-weight: 500; line-height: 1.2; white-space: nowrap;
}

/* ---------- Training step line ---------- */
.card.tall { height: 322px; min-height: 322px; display: flex; flex-direction: column; }
.step-wrap { margin-top: auto; }
.step-svg { width: 100%; height: auto; display: block; overflow: visible; }
.step-pill { filter: drop-shadow(0 6px 16px rgba(0, 0, 0, .10)); }

/* ---------- FPS dot matrix ---------- */
.fnum {
    font-size: 44px; font-weight: 500; letter-spacing: -0.02em; line-height: 1;
    color: var(--ink); margin: 2px 0 16px 0; font-variant-numeric: tabular-nums;
}
.fnum .unit { margin-left: 4px; }
.dm { display: grid; grid-template-columns: repeat(9, 9px); gap: 3px; }
.dm-cell { width: 9px; height: 9px; border-radius: 3px; background: var(--control); display: block; }
.dm-axis { display: flex; justify-content: space-between; font-size: 12px; color: var(--faded); margin-top: 7px; width: 105px; }
.dm-cap { font-size: 12px; color: var(--faded); margin-top: 10px; line-height: 1.45; }
.dm-wrap { display: flex; gap: 22px; align-items: center; flex-wrap: wrap; }
.dm-side { flex: 1 1 180px; min-width: 0; }
.dm-k b { font-size: 24px; font-weight: 500; color: var(--ink); margin-right: 6px; }
.dm-k span { font-size: 12px; color: var(--gray); }
.dm-line { font-size: 12px; color: var(--gray); margin-top: 2px; }

/* ---------- Insight gradient card ---------- */
.insight {
    background: linear-gradient(200deg, #F29A6B 0%, #EFCE8E 22%, #2E63AF 55%, #13224F 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.55) !important;
    display: flex; flex-direction: column; justify-content: space-between;
    overflow: hidden; color: #FFFFFF;
}
.insight::after {
    content: ""; position: absolute; inset: 0; pointer-events: none;
    background: linear-gradient(180deg, rgba(10, 18, 44, 0) 28%, rgba(10, 18, 44, 0.55) 58%, rgba(8, 14, 36, 0.86) 100%);
}
.insight-noise {
    position: absolute; inset: 0; opacity: 0.08; mix-blend-mode: overlay; pointer-events: none;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
}
.insight-chip {
    position: relative; z-index: 2; align-self: flex-start;
    background: rgba(255, 255, 255, 0.18); border: 1px solid rgba(255, 255, 255, 0.35);
    backdrop-filter: blur(6px); color: #FFFFFF; font-size: 12px; font-weight: 400;
    padding: 6px 12px; border-radius: 999px; line-height: 1.2;
}
.insight-body { position: relative; z-index: 2; }
.insight-num {
    font-size: 68px; font-weight: 300; line-height: 1; letter-spacing: -0.03em;
    color: #FFFFFF;
}
.insight-lead { font-size: 15px; font-weight: 500; color: #FFFFFF; margin-top: 10px; line-height: 1.35; }
.insight-note { font-size: 12px; color: rgba(255, 255, 255, 0.94); margin-top: 4px; line-height: 1.5; }

/* ---------- Tables ---------- */
.tbl-wrap { overflow-x: auto; }
.tbl-scroll { max-height: 420px; overflow-y: auto; }
.tbl { width: 100%; border-collapse: collapse; font-size: 14px; }
.tbl th {
    position: sticky; top: 0; background: var(--card); text-align: left;
    font-size: 12px; font-weight: 400; color: var(--gray);
    padding: 10px 12px; border-bottom: 1px solid var(--line); white-space: nowrap; z-index: 1;
}
.tbl td {
    padding: 9px 12px; height: 40px; border-bottom: 1px solid var(--line);
    color: var(--ink); font-size: 14px; white-space: nowrap;
}
.tbl tbody tr:last-child td { border-bottom: none; }
.tbl tbody tr:hover td { background: #F0F0F1; }
.tbl th.num, .tbl td.num { text-align: right; }
.tbl tbody tr.hl td { background: #E6EEFF; }
.tbl tbody tr.hl:hover td { background: #DCE8FF; }
.tbl.compact td, .tbl.compact th { padding: 6px 8px; font-size: 12px; height: 32px; }
.tbl.compact th:first-child, .tbl.compact td:first-child { padding-left: 0; }
.tbl.compact th:last-child, .tbl.compact td:last-child { padding-right: 0; }
.tbl.compact td.num, .tbl.compact th.num { padding-right: 12px; }

/* ---------- Detection bits ---------- */
.bucket-bar { display: flex; gap: 2px; height: 12px; border-radius: 999px; background: #FFFFFF; overflow: hidden; margin-top: 16px; }
.bucket-seg { height: 100%; min-width: 4px; }
.bucket-legend { display: flex; flex-wrap: wrap; gap: 6px 14px; margin-top: 9px; }
.bleg { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--gray); white-space: nowrap; }
.bleg i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.bleg b { color: var(--ink); font-weight: 500; margin-left: 2px; font-variant-numeric: tabular-nums; }
.hairline { height: 1px; background: var(--line); margin: 16px 0 12px 0; }
.subhead { font-size: 12px; color: var(--gray); margin-bottom: 4px; }
.img-label { font-size: 12px; color: var(--gray); margin-bottom: 4px; }
.cmp-block { padding: 10px 0 12px 0; border-bottom: 1px solid var(--line); }
.cmp-block:first-of-type { padding-top: 0; }
.cmp-block:last-child { border-bottom: none; padding-bottom: 0; }
.cmp-name { font-size: 12px; color: var(--gray); margin-bottom: 4px; }
.cmp-num {
    font-size: 44px; font-weight: 500; letter-spacing: -0.02em; line-height: 1.05;
    color: var(--ink); display: flex; align-items: center; gap: 8px; font-variant-numeric: tabular-nums;
}
.cmp-time { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; padding: 7px 0; border-bottom: 1px solid var(--line); }
.cmp-time:last-child { border-bottom: none; }
.cmp-time .t-name { font-size: 12px; color: var(--gray); }
.cmp-time .t-val { font-size: 20px; font-weight: 500; color: var(--ink); display: inline-flex; align-items: center; gap: 6px; font-variant-numeric: tabular-nums; }
.cmp-time .t-val .unit { font-size: 12px; }
.dm-pair { display: flex; gap: 28px; flex-wrap: wrap; }
.dm-group { flex: 1 1 220px; min-width: 0; }

/* ---------- Responsive ---------- */
@media (max-width: 1024px) {
    .block-container { padding: 74px 20px 32px 20px !important; }
    [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"].st-key-navbar { padding: 9px 20px !important; }
}
@media (hover: none) {
    .exp-col .tip { display: none !important; }
}
@media (max-width: 768px) {
    .block-container { padding: 114px 16px 28px 16px !important; }
    [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"].st-key-navbar { padding: 9px 16px !important; }
    .exp-col .tip { display: none !important; }
    .st-key-navbar [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 8px !important; row-gap: 8px !important; align-items: center !important; }
    .st-key-navbar [data-testid="stColumn"] { flex: 1 1 100% !important; width: 100% !important; min-width: 0 !important; max-width: 100% !important; }
    .st-key-navbar [data-testid="stColumn"]:nth-child(1) { flex: 1 1 auto !important; width: auto !important; min-width: 0 !important; max-width: none !important; }
    .st-key-navbar [data-testid="stColumn"]:nth-child(2) { order: 3; flex: 1 1 100% !important; width: 100% !important; }
    .st-key-navbar [data-testid="stColumn"]:nth-child(3) { order: 2; flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; max-width: none !important; }
    .st-key-navbar .brand, .st-key-navbar .nav-right { min-height: 30px; }
    .st-key-navbar .brand { flex: 1 1 auto; }
    .st-key-navbar .nav-right { width: auto; }
    .st-key-navbar [data-testid="stButtonGroup"] { width: 100% !important; }
    .st-key-navbar [data-testid="stButtonGroup"] [role="radiogroup"] { width: 100% !important; }

    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important; max-width: 100% !important;
    }

    .page-title { font-size: 34px; }
    .big-num { font-size: 48px; }
    .num44 { font-size: 36px; }
    .mnum { font-size: 48px; }
    .cmp-num { font-size: 36px; }
    .fnum { font-size: 36px; }
    .insight-num { font-size: 56px; }
    .insight { min-height: 230px; }
    .card { padding: 18px; }
    [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] { padding: 18px !important; }
    .cmp-word { padding-bottom: 0; text-align: left; }
    .exp-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); row-gap: 10px; }
    .exp-col:nth-child(3n + 1) { border-left: none; }
    .exp-bar-wrap { height: 150px; }
    .exp-bar { width: 34px; }
    .exp-col { padding: 12px 6px 0 6px; }
    .exp-val { font-size: 20px; }
    .exp-full { display: none; }
    .exp-mini { display: inline; }
    .card.tall { height: auto; min-height: 0; }
    .card-sub { white-space: normal; }
}
</style>
"""

_SVG_OPEN = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
)
BRAND_MARK = (
    '<div class="brand-mark">'
    + _SVG_OPEN + '<circle cx="12" cy="12" r="3"/><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7z"/></svg>'
    + '</div>'
)


@st.cache_resource(show_spinner=False)
def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)


@st.cache_data(show_spinner=False)
def load_training_history(model_key: str):
    csv_path = MODELS[model_key]["run_dir"] / "results.csv"
    if not csv_path.exists():
        return None
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None
    df.columns = [c.strip() for c in df.columns]
    series = {}
    for src, dst in [
        ("metrics/precision(B)", "Precision"),
        ("metrics/recall(B)", "Recall"),
        ("metrics/mAP50(B)", "mAP@50"),
    ]:
        if src in df.columns:
            series[dst] = pd.to_numeric(df[src], errors="coerce")
    if not series:
        return None
    out = pd.DataFrame(series)
    out.insert(0, "Epoch", range(1, len(out) + 1))
    return out


def run_inference(model: YOLO, image: Image.Image, conf: float, iou: float):
    """Jalankan prediksi dan kembalikan (annotated_rgb, df_deteksi, elapsed_ms)."""
    t0 = time.perf_counter()
    results = model.predict(source=image, conf=conf, iou=iou, device=DEVICE, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = results[0]

    annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
    boxes = result.boxes
    rows = []
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        names = result.names
        for idx in np.argsort(-confs):
            x1, y1, x2, y2 = xyxy[idx]
            rows.append(
                {
                    "No": len(rows) + 1,
                    "Kelas": names.get(clss[idx], str(clss[idx])),
                    "Confidence": round(float(confs[idx]), 3),
                    "x1": round(float(x1), 1),
                    "y1": round(float(y1), 1),
                    "x2": round(float(x2), 1),
                    "y2": round(float(y2), 1),
                }
            )
    return annotated, pd.DataFrame(rows), elapsed_ms


# --------------------------------------------------------------------------
# HTML builders
# --------------------------------------------------------------------------

def brand_html() -> str:
    return (
        f'<div class="brand">{BRAND_MARK}'
        '<span>Aerial<span style="font-weight:300">Vision</span></span></div>'
    )


def delta_badge(value, digits: int = 3, unit: str = "") -> str:
    if value is None:
        return ""
    thresh = 0.5 * (10 ** -digits)
    txt = "0" if abs(value) < thresh else f"{value:+.{digits}f}"
    if unit:
        txt += f" {unit}"
    return f'<span class="delta">{txt}</span>'


def card_head(title: str, sub: str = "") -> str:
    sub_html = f'<div class="card-sub">{sub}</div>' if sub else ""
    return f'<div class="card-head"><div class="card-title">{title}</div>{sub_html}</div>'


def hatch_style(color: str, light: str) -> str:
    return f"repeating-linear-gradient(45deg, {color} 0 5px, {light} 5px 7px)"


def progress_bar_html(value: float, color: str, light: str) -> str:
    pct = max(0.0, min(1.0, value)) * 100.0
    return (
        f'<div class="pbar"><div class="pbar-fill" style="width:{pct:.1f}%;'
        f'background:{hatch_style(color, light)};"></div></div>'
    )


def experiment_columns_html(selected_key: str) -> str:
    top = max(m["map50_95"] for m in MODELS.values())
    parts = [
        '<div class="card" style="padding-bottom:22px;">',
        card_head("Perbandingan eksperimen", "mAP@50:95 · arahkan kursor untuk detail"),
        '<div class="exp-grid">',
    ]
    for key, m in MODELS.items():
        sel = key == selected_key
        h = max(4.0, m["map50_95"] / top * 100.0)
        tip = (
            '<div class="tip">'
            f'<span>mAP@50 <b>{m["map50"]:.3f}</b></span><i></i>'
            f'<span>Precision <b>{m["p"]:.3f}</b></span><i></i>'
            f'<span>Recall <b>{m["r"]:.3f}</b></span>'
            '</div>'
        )
        cls = "exp-col selected" if sel else "exp-col"
        parts.append(
            f'<div class="{cls}">{tip}'
            f'<div class="exp-name"><span class="exp-full">{m["short_label"]}</span>'
            f'<span class="exp-mini">{m["short"]}</span></div>'
            f'<div class="exp-val">{m["map50_95"]:.3f}</div>'
            f'<div class="exp-bar-wrap"><div class="exp-bar" style="height:{h:.1f}%"></div></div>'
            '</div>'
        )
    parts.append('</div></div>')
    return "".join(parts)


def selected_model_card_html(key: str, comp_key) -> str:
    m = MODELS[key]
    cmp_m = MODELS[comp_key] if comp_key else None
    delta_map = delta_badge(m["map50_95"] - cmp_m["map50_95"]) if cmp_m else ""
    rows = [
        ("Precision", m["p"], cmp_m["p"] if cmp_m else None, "#16A836", "#8FD9A4"),
        ("Recall", m["r"], cmp_m["r"] if cmp_m else None, "#F2378A", "#F9A8CC"),
        ("F1", m["f1"], cmp_m["f1"] if cmp_m else None, "#1E5DEE", "#8FB2F7"),
    ]
    rows_html = []
    for name, val, cmp_val, color, light in rows:
        d = delta_badge(val - cmp_val) if cmp_val is not None else ""
        rows_html.append(
            '<div class="mrow">'
            f'<div class="mrow-head"><span class="mrow-name">{name}</span>'
            f'<span class="mrow-val">{val:.3f}{d}</span></div>'
            f'{progress_bar_html(val, color, light)}'
            '</div>'
        )
    return (
        '<div class="card" style="height:100%;">'
        + card_head("Model terpilih", m["short_label"])
        + '<div class="mcap">mAP@50:95</div>'
        + f'<div class="mnum">{m["map50_95"]:.3f}{delta_map}</div>'
        + "".join(rows_html)
        + "</div>"
    )


def step_line_svg(hist: pd.DataFrame, metric: str = "mAP@50", w: int = 360, h: int = 176):
    vals = hist[metric].dropna().tolist()
    n = len(vals)
    if n < 2:
        return None
    pad_l, pad_r, pad_t, pad_b = 10, 10, 30, 12
    lo = max(0.0, math.floor((min(vals) - 0.05) * 10) / 10)
    hi = min(1.0, math.ceil((max(vals) + 0.02) * 10) / 10)
    if hi - lo < 0.1:
        hi = min(1.0, lo + 0.1)
    xs = [pad_l + i * (w - pad_l - pad_r) / (n - 1) for i in range(n)]
    ys = [pad_t + (1 - (v - lo) / (hi - lo)) * (h - pad_t - pad_b) for v in vals]
    base = h - pad_b

    lines = "".join(
        f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{base:.1f}" '
        f'stroke="#F2378A" stroke-opacity="0.16" stroke-width="1"/>'
        for x, y in zip(xs, ys)
    )
    path = f"M {xs[0]:.1f} {ys[0]:.1f} "
    for i in range(1, n):
        path += f"H {xs[i]:.1f} V {ys[i]:.1f} "

    best_i = max(range(n), key=lambda i: vals[i])
    bx, by = xs[best_i], ys[best_i]
    pill_w, pill_h = 54, 22
    if best_i > n * 0.55:
        rx = max(0.0, bx - pill_w)
    else:
        rx = min(w - pill_w, bx)
    ry = max(0.0, by - 30)
    pill = (
        '<g class="step-pill">'
        f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{pill_w}" height="{pill_h}" rx="11" fill="#FFFFFF"/>'
        f'<text x="{rx + pill_w / 2:.1f}" y="{ry + 15:.1f}" text-anchor="middle" '
        'font-size="12" fill="#0C0C0D" '
        'style="font-family: Geist, Inter, sans-serif;">'
        f'{vals[best_i]:.3f}</text></g>'
    )
    point = (
        f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="4.2" fill="#FFFFFF" '
        'stroke="#F2378A" stroke-width="3"/>'
    )
    svg = (
        f'<svg class="step-svg" viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid meet" '
        'role="img" aria-label="Riwayat training">'
        f'{lines}'
        f'<path d="{path}" fill="none" stroke="#F2378A" stroke-width="3" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        f'{point}{pill}'
        '</svg>'
    )
    return svg, vals[best_i], best_i + 1, n, lo, hi


def training_card_html(key: str) -> str:
    m = MODELS[key]
    hist = load_training_history(key)
    res = step_line_svg(hist) if hist is not None else None
    if res is None:
        body = '<div class="step-wrap"><div class="caption">results.csv tidak ditemukan untuk model ini.</div></div>'
    else:
        svg, best_val, best_ep, n, lo, hi = res
        body = (
            '<div class="step-wrap">'
            f'{svg}'
            '<div class="dm-axis" style="width:100%;margin-top:6px;">'
            f'<span>epoch 1</span><span>epoch {n}</span></div>'
            f'<div class="dm-cap" style="margin-top:6px;">mAP@50 per epoch · terbaik '
            f'{best_val:.3f} pada epoch {best_ep}</div>'
            '</div>'
        )
    return (
        '<div class="card tall">'
        + card_head("Riwayat training", m["short_label"])
        + body
        + "</div>"
    )


def dot_matrix_cells(filled_flags, color: str) -> str:
    """filled_flags: list of (filled: bool, full: bool) panjang 81, urut kiri->kanan, atas->bawah."""
    cells = []
    for filled, full in filled_flags:
        if filled:
            op = "1" if full else "0.45"
            cells.append(f'<span class="dm-cell" style="background:{color};opacity:{op};"></span>')
        else:
            cells.append('<span class="dm-cell"></span>')
    return "".join(cells)


def fps_dot_matrix_html(fps: float, color: str = "#1E5DEE") -> str:
    filled = max(0, min(81, int(round(fps / 1.5))))
    flags = []
    for r in range(9):
        for c in range(9):
            idx = r * 9 + c
            # isi dari kiri-bawah ke atas
            filled_here = idx >= (81 - filled)
            flags.append((filled_here, idx == 81 - filled if filled_here else False))
    return f'<div class="dm">{"".join(dot_matrix_cells(flags, color))}</div>'


def fps_card_html(key: str) -> str:
    m = MODELS[key]
    return (
        '<div class="card tall">'
        + card_head("Kecepatan", m["short_label"])
        + f'<div class="fnum">{m["fps"]:.1f}<span class="unit">FPS</span></div>'
        + fps_dot_matrix_html(m["fps"])
        + '<div class="dm-cap">1 kotak = 1,5 FPS · 81 kotak = 121,5 FPS<br>data evaluasi</div>'
        + "</div>"
    )


def insight_card_html() -> str:
    best_key = max(MODELS, key=lambda k: MODELS[k]["map50_95"])
    m = MODELS[best_key]
    return (
        '<div class="card insight tall">'
        '<div class="insight-noise"></div>'
        '<span class="insight-chip">Highlight</span>'
        '<div class="insight-body">'
        f'<div class="insight-num">{m["map50_95"] * 100:.1f}%</div>'
        f'<div class="insight-lead">{m["short"]} unggul di mAP@50:95</div>'
        f'<div class="insight-note">F1 {m["f1"]:.3f} dan {m["fps"]:.1f} FPS — akurat sekaligus tercepat.</div>'
        '</div>'
        '</div>'
    )


def html_table(headers, rows, numeric_cols, highlight_row=None, compact=False, max_height=None):
    ths = "".join(
        f'<th class="{"num" if i in numeric_cols else ""}">{h}</th>' for i, h in enumerate(headers)
    )
    body = []
    for r_i, row in enumerate(rows):
        cls = ' class="hl"' if (highlight_row is not None and r_i == highlight_row) else ""
        tds = "".join(
            f'<td class="{"num" if i in numeric_cols else ""}">{c}</td>' for i, c in enumerate(row)
        )
        body.append(f"<tr{cls}>{tds}</tr>")
    cls_wrap = "tbl-wrap" + (" tbl-scroll" if max_height else "")
    style = f' style="max-height:{max_height}px;"' if max_height else ""
    return (
        f'<div class="{cls_wrap}"><table class="tbl{(" compact" if compact else "")}">'
        f'<thead><tr>{ths}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def metrics_table_html(selected_key: str) -> str:
    headers = [
        "Model", "Precision", "Recall", "F1", "mAP@50", "mAP@75", "mAP@50:95",
        "FPPI", "FNR", "FPS", "Params (M)",
    ]
    keys = list(MODELS.keys())
    rows = []
    for k in keys:
        m = MODELS[k]
        rows.append([
            m["label"], f'{m["p"]:.3f}', f'{m["r"]:.3f}', f'{m["f1"]:.3f}', f'{m["map50"]:.3f}',
            f'{m["map75"]:.3f}', f'{m["map50_95"]:.3f}', f'{m["fppi"]:.3f}', f'{m["fnr"]:.3f}',
            f'{m["fps"]:.1f}', f'{m["params_m"]:.2f}',
        ])
    return html_table(headers, rows, numeric_cols=set(range(1, 11)),
                      highlight_row=keys.index(selected_key), max_height=420)


CSV_TO_MODEL = {
    "Exp2_Baseline": "Exp2_Finetuned_Pretrained",
    "Exp3_Ciccone": "Exp3_Ciccone_P2_PBFPN",
    "Exp4_Zhao": "Exp4_Zhao_ProxyVis_TL",
    "Exp5_CicconeZhao": "Exp5_Ciccone_Zhao_TL",
    "ModelA_2Stage_Plain": "ModelA_Stage2_Mixed",
    "ModelB_2Stage_CZ": "ModelB_Stage2_Mixed",
}


@st.cache_data(show_spinner=False)
def load_eval_csv(filename: str):
    csv_path = MODEL_V2_ROOT / "eval_in_the_light" / filename
    if not csv_path.exists():
        return None
    try:
        return pd.read_csv(csv_path)
    except Exception:
        return None


def _model_label(csv_name: str) -> str:
    key = CSV_TO_MODEL.get(csv_name)
    return MODELS[key]["label"] if key in MODELS else csv_name


def c2a_metrics_table_html(selected_key: str) -> str:
    df = load_eval_csv("c2a_clean_test_overall.csv")
    if df is None or df.empty:
        return '<div class="caption">Hasil evaluasi C2A Clean Test tidak ditemukan.</div>'
    headers = [
        "Model", "Precision", "Recall", "F1", "AP@50", "AP@75", "AP@50:95",
        "FPPI", "FPS",
    ]
    rows = []
    highlight = None
    for _, r in df.iterrows():
        if CSV_TO_MODEL.get(r["Model"]) == selected_key:
            highlight = len(rows)
        rows.append([
            _model_label(r["Model"]), f'{r["P@0.25"]:.3f}', f'{r["R@0.25"]:.3f}',
            f'{r["F1@0.25"]:.3f}', f'{r["AP@50"]:.3f}', f'{r["AP@75"]:.3f}',
            f'{r["AP@50:95"]:.3f}', f'{r["FPPI"]:.3f}', f'{r["FPS"]:.1f}',
        ])
    return html_table(headers, rows, numeric_cols=set(range(1, 9)),
                      highlight_row=highlight, max_height=420)


def cross_domain_table_html(selected_key: str) -> str:
    df = load_eval_csv("cross_domain_summary.csv")
    if df is None or df.empty:
        return '<div class="caption">Ringkasan lintas-domain tidak ditemukan.</div>'
    headers = [
        "Model", "SARD AP@50", "SARD R@50 Wide", "SARD FPPI", "C2A AP@50",
        "C2A AP@50:95", "C2A R@50 Tiny × Persegi", "C2A R@50 Tiny × Non-Upright",
        "C2A R@50 Micro (<8×8)",
    ]
    value_cols = [
        "SARD AP@50", "SARD R@50 Wide", "SARD FPPI", "C2A AP@50",
        "C2A AP@50:95", "C2A R@50 Tiny x Persegi-ish",
        "C2A R@50 Tiny x Non-Upright", "C2A R@50 Micro (<8x8)",
    ]
    rows = []
    highlight = None
    for _, r in df.iterrows():
        if CSV_TO_MODEL.get(r["Model"]) == selected_key:
            highlight = len(rows)
        rows.append([_model_label(r["Model"])] + [f'{float(r[c]):.3f}' for c in value_cols])
    return html_table(headers, rows, numeric_cols=set(range(1, len(headers))),
                      highlight_row=highlight, max_height=420)


def confidence_buckets_html(confs) -> str:
    confs = list(confs)
    buckets = [
        ("Tinggi ≥ 0.60", sum(1 for c in confs if c >= 0.60), "#1E5DEE", "#8FB2F7"),
        ("Sedang 0.40–0.60", sum(1 for c in confs if 0.40 <= c < 0.60), "#16A836", "#8FD9A4"),
        ("Rendah < 0.40", sum(1 for c in confs if c < 0.40), "#F2378A", "#F9A8CC"),
    ]
    segs = []
    for name, count, color, light in buckets:
        if count > 0:
            segs.append(
                f'<div class="bucket-seg" style="flex:{count} 1 0;'
                f'background:{hatch_style(color, light)};"></div>'
            )
    bar = f'<div class="bucket-bar">{"".join(segs)}</div>'
    legend = "".join(
        f'<span class="bleg"><i style="background:{color}"></i>{name} <b>{count}</b></span>'
        for name, count, color, light in buckets
    )
    return bar + f'<div class="bucket-legend">{legend}</div>'


def confidence_matrix_html(confs, color: str = "#1E5DEE") -> str:
    confs = [float(c) for c in confs]
    bins = [0] * 9
    for c in confs:
        bins[min(8, max(0, int(c * 10)))] += 1
    peak = -1
    if any(bins):
        peak = max(range(9), key=lambda i: (bins[i], i))
    flags = []
    for row in range(8, -1, -1):
        for col in range(9):
            filled = bins[col] > row
            flags.append((filled, filled and col == peak))
    grid = f'<div class="dm">{"".join(dot_matrix_cells(flags, color))}</div>'
    if confs:
        med = float(np.median(confs))
        side = (
            f'<div class="dm-k"><b>{len(confs)}</b><span>deteksi</span></div>'
            f'<div class="dm-line">rentang {min(confs):.3f}–{max(confs):.3f}</div>'
            f'<div class="dm-line">median {med:.3f}</div>'
        )
    else:
        side = '<div class="dm-k"><b>0</b><span>deteksi</span></div>'
    return (
        '<div class="dm-wrap">'
        f'<div>{grid}<div class="dm-axis"><span>0.0</span><span>1.0</span></div></div>'
        f'<div class="dm-side">{side}'
        '<div class="dm-cap">1 kotak = 1 deteksi · kolom = rentang confidence 0.1</div>'
        '</div></div>'
    )


def detections_table_html(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return '<div class="caption">Tidak ada deteksi pada ambang ini.</div>'
    rows = []
    for _, r in df.iterrows():
        bbox = f'{r["x1"]:.0f}, {r["y1"]:.0f} → {r["x2"]:.0f}, {r["y2"]:.0f}'
        rows.append([str(int(r["No"])), f'{r["Confidence"]:.3f}', bbox])
    return html_table(["No", "Conf", "BBox (x1, y1 → x2, y2)"], rows, numeric_cols={0, 1},
                      compact=True, max_height=220)


# --------------------------------------------------------------------------
# Page head / shared controls
# --------------------------------------------------------------------------

def render_title_row(title: str):
    outer = st.columns([1.35, 1], vertical_alignment="bottom", gap="medium")
    with outer[0]:
        st.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    with outer[1]:
        rows = st.columns([1, 0.42, 1], vertical_alignment="bottom", gap="small")
        with rows[0]:
            a_key = st.selectbox(
                "Model",
                options=list(MODELS.keys()),
                format_func=lambda k: MODELS[k]["short_label"],
                key="sel_a",
                label_visibility="collapsed",
            )
        with rows[1]:
            st.markdown('<div class="cmp-word">dibandingkan</div>', unsafe_allow_html=True)
        with rows[2]:
            b_key = st.selectbox(
                "Pembanding",
                options=["none"] + list(MODELS.keys()),
                format_func=lambda k: "Tanpa pembanding" if k == "none" else MODELS[k]["short_label"],
                key="sel_b",
                label_visibility="collapsed",
            )
    if not a_key:
        a_key = list(MODELS.keys())[0]
    if not b_key:
        b_key = "none"
    comp_key = b_key if (b_key != "none" and b_key != a_key) else None
    return a_key, comp_key


def render_controls():
    c = st.columns([1.15, 1, 1], gap="medium", vertical_alignment="bottom")
    with c[0]:
        source = st.segmented_control(
            "Sumber gambar",
            options=["Upload", "Kamera"],
            default="Upload",
            required=True,
            key="source_mode",
            label_visibility="collapsed",
            width="stretch",
        )
    with c[1]:
        conf = st.slider("Confidence", 0.05, 0.95, DEFAULT_CONF, 0.05, key="conf")
    with c[2]:
        iou = st.slider("IoU", 0.10, 0.90, DEFAULT_IOU, 0.05, key="iou")
    return (source or "Upload"), conf, iou


def render_picker(source: str):
    if source == "Upload":
        up = st.file_uploader(
            "Tarik & lepas gambar ke sini, atau pilih file (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
        )
        if up is not None:
            return Image.open(up).convert("RGB"), Path(up.name).stem
        return None, "gambar"
    shot = st.camera_input("Ambil foto dengan kamera", key="camera_shot")
    st.markdown(
        '<div class="hint-line">Kamera browser aktif di localhost atau HTTPS. Model dilatih pada '
        'citra aerial/tampak atas.</div>',
        unsafe_allow_html=True,
    )
    if shot is not None:
        return Image.open(shot).convert("RGB"), "kamera"
    return None, "kamera"


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------

def render_evaluation(a_key: str, comp_key):
    row1 = st.columns([2, 1], gap="medium")
    with row1[0]:
        st.markdown(experiment_columns_html(a_key), unsafe_allow_html=True)
    with row1[1]:
        st.markdown(selected_model_card_html(a_key, comp_key), unsafe_allow_html=True)

    row2 = st.columns([1, 1, 1], gap="medium")
    with row2[0]:
        st.markdown(training_card_html(a_key), unsafe_allow_html=True)
    with row2[1]:
        st.markdown(fps_card_html(a_key), unsafe_allow_html=True)
    with row2[2]:
        st.markdown(insight_card_html(), unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(
            card_head("Tabel metrik · SARD Test", f"Data evaluasi SARD · {len(MODELS)} model · baris terpilih disorot"),
            unsafe_allow_html=True,
        )
        st.markdown(metrics_table_html(a_key), unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(
            card_head("Tabel metrik · C2A Clean Test", f"Domain C2A (objek kecil/pose) · {len(MODELS)} model · baris terpilih disorot"),
            unsafe_allow_html=True,
        )
        st.markdown(c2a_metrics_table_html(a_key), unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(
            card_head("Ringkasan lintas-domain", "SARD Test vs C2A Clean Test · baris terpilih disorot"),
            unsafe_allow_html=True,
        )
        st.markdown(cross_domain_table_html(a_key), unsafe_allow_html=True)


def png_bytes(annotated) -> bytes:
    buf = BytesIO()
    Image.fromarray(annotated).save(buf, format="PNG")
    return buf.getvalue()


def render_detection(a_key: str, comp_key):
    active = st.session_state.get("_det_active", False)

    # ---------- State kosong: dropzone penuh, kartu lain tidak ditampilkan ----------
    if not active:
        with st.container(border=True):
            st.markdown(card_head("Sumber gambar", "JPG / PNG · kamera browser"), unsafe_allow_html=True)
            source, conf, iou = render_controls()
            image, filename = render_picker(source)
            if image is None:
                st.markdown(
                    '<div class="hint-line">Belum ada gambar. Pilih file atau ambil foto untuk '
                    'menjalankan deteksi.</div>',
                    unsafe_allow_html=True,
                )
        if image is not None:
            st.session_state["_det_active"] = True
            st.rerun()
        return

    # ---------- State ada gambar ----------
    cols = st.columns([2, 1], gap="medium")
    outputs = []
    image = None
    source = "Upload"
    conf, iou = DEFAULT_CONF, DEFAULT_IOU

    with cols[0]:
        with st.container(border=True):
            img_title = "Perbandingan anotasi" if comp_key else "Anotasi"
            sub = (
                f'{MODELS[a_key]["short_label"]} vs {MODELS[comp_key]["short_label"]}'
                if comp_key else MODELS[a_key]["short_label"]
            )
            st.markdown(card_head(img_title, sub), unsafe_allow_html=True)
            source, conf, iou = render_controls()
            image, filename = render_picker(source)

            if image is not None:
                run_keys = [a_key, comp_key] if comp_key else [a_key]
                for k in run_keys:
                    model = load_model(str(MODELS[k]["weights"]))
                    ann, df_k, ms = run_inference(model, image, conf, iou)
                    outputs.append({"key": k, "annotated": ann, "df": df_k, "ms": ms})

                if comp_key:
                    ic = st.columns(2, gap="small")
                    for i, out in enumerate(outputs):
                        with ic[i]:
                            st.markdown(
                                f'<div class="img-label">{MODELS[out["key"]]["short_label"]}</div>',
                                unsafe_allow_html=True,
                            )
                            st.image(out["annotated"], width="stretch")
                    bcols = st.columns(2, gap="small")
                    with bcols[0]:
                        st.download_button(
                            f'Unduh {MODELS[outputs[0]["key"]]["short"]}', data=png_bytes(outputs[0]["annotated"]),
                            file_name=f'deteksi_{outputs[0]["key"]}_{filename}.png', mime="image/png",
                            width="stretch", type="primary",
                        )
                    with bcols[1]:
                        st.download_button(
                            f'Unduh {MODELS[outputs[1]["key"]]["short"]}', data=png_bytes(outputs[1]["annotated"]),
                            file_name=f'deteksi_{outputs[1]["key"]}_{filename}.png', mime="image/png",
                            width="stretch", type="secondary",
                        )
                else:
                    out = outputs[0]
                    st.image(out["annotated"], width="stretch")
                    bcols = st.columns([1, 1, 1.3], gap="small")
                    with bcols[0]:
                        st.download_button(
                            "Unduh gambar", data=png_bytes(out["annotated"]),
                            file_name=f'deteksi_{a_key}_{filename}.png', mime="image/png",
                            width="stretch", type="primary",
                        )
                    with bcols[1]:
                        csv_bytes = out["df"].to_csv(index=False).encode("utf-8") if len(out["df"]) else b"No,Confidence\n"
                        st.download_button(
                            "Unduh CSV", data=csv_bytes,
                            file_name=f'deteksi_{a_key}_{filename}.csv', mime="text/csv",
                            width="stretch", type="secondary", disabled=len(out["df"]) == 0,
                        )
            else:
                st.markdown(
                    '<div class="hint-line">Belum ada gambar. Pilih file atau ambil foto untuk '
                    'menjalankan deteksi.</div>',
                    unsafe_allow_html=True,
                )

    if image is None:
        st.session_state["_det_active"] = False
        st.rerun()
        return

    # ---------- Kartu kanan: hasil ----------
    with cols[1]:
        with st.container(border=True):
            if comp_key:
                out_a, out_b = outputs[0], outputs[1]
                delta_n = len(out_b["df"]) - len(out_a["df"])
                html = [card_head("Manusia terdeteksi", "")]
                for i, out in enumerate(outputs):
                    m = MODELS[out["key"]]
                    badge = delta_badge(delta_n, digits=0) if i == 1 else ""
                    confs = out["df"]["Confidence"].tolist() if len(out["df"]) else []
                    html.append(
                        '<div class="cmp-block">'
                        f'<div class="cmp-name">{m["short_label"]}</div>'
                        f'<div class="cmp-num">{len(out["df"])}{badge}</div>'
                        f'{confidence_buckets_html(confs)}'
                        '</div>'
                    )
                st.markdown("".join(html), unsafe_allow_html=True)
            else:
                out = outputs[0]
                m = MODELS[a_key]
                confs = out["df"]["Confidence"].tolist() if len(out["df"]) else []
                html = [
                    card_head("Manusia terdeteksi", m["short_label"]),
                    f'<div class="big-num">{len(out["df"])}</div>',
                    f'<div class="caption" style="margin-top:6px;">objek kelas human · confidence ≥ {conf:.2f}</div>',
                    confidence_buckets_html(confs),
                    '<div class="hairline"></div>',
                    '<div class="subhead">Detail deteksi</div>',
                    detections_table_html(out["df"]),
                ]
                st.markdown("".join(html), unsafe_allow_html=True)

    # ---------- Baris bawah: waktu inferensi + sebaran confidence ----------
    row2 = st.columns([1, 2], gap="medium")
    with row2[0]:
        with st.container(border=True):
            if comp_key:
                out_a, out_b = outputs[0], outputs[1]
                ma, mb = MODELS[out_a["key"]], MODELS[out_b["key"]]
                rows = [
                    f'<div class="cmp-time"><span class="t-name">{ma["short_label"]}</span>'
                    f'<span class="t-val">{out_a["ms"]:.0f}<span class="unit">ms</span></span></div>',
                    f'<div class="cmp-time"><span class="t-name">{mb["short_label"]}</span>'
                    f'<span class="t-val">{out_b["ms"]:.0f}<span class="unit">ms</span>'
                    f'{delta_badge(out_b["ms"] - out_a["ms"], digits=0, unit="ms")}</span></div>',
                ]
                st.markdown(
                    card_head("Waktu inferensi", DEVICE_LABEL) + "".join(rows),
                    unsafe_allow_html=True,
                )
            else:
                out = outputs[0]
                st.markdown(
                    card_head("Waktu inferensi", DEVICE_LABEL)
                    + f'<div class="num44">{out["ms"]:.0f}<span class="unit"> ms</span></div>'
                    + '<div class="caption" style="margin-top:6px;">preprocess, inferensi, dan NMS</div>',
                    unsafe_allow_html=True,
                )
    with row2[1]:
        with st.container(border=True):
            if comp_key:
                groups = []
                for out in outputs:
                    confs = out["df"]["Confidence"].tolist() if len(out["df"]) else []
                    groups.append(
                        '<div class="dm-group">'
                        f'<div class="cmp-name">{MODELS[out["key"]]["short_label"]}</div>'
                        f'{confidence_matrix_html(confs)}'
                        '</div>'
                    )
                st.markdown(
                    card_head("Sebaran confidence", "tiap kotak = 1 deteksi")
                    + f'<div class="dm-pair">{"".join(groups)}</div>',
                    unsafe_allow_html=True,
                )
            else:
                out = outputs[0]
                confs = out["df"]["Confidence"].tolist() if len(out["df"]) else []
                st.markdown(
                    card_head("Sebaran confidence", MODELS[a_key]["short_label"])
                    + confidence_matrix_html(confs),
                    unsafe_allow_html=True,
                )


def main():
    st.set_page_config(
        page_title="AerialVision",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    # Navbar: brand · menu Deteksi/Evaluasi · chip device
    with st.container(key="navbar"):
        c1, c2, c3 = st.columns([1.3, 1.15, 0.45], vertical_alignment="center", gap="small")
        with c1:
            st.markdown(brand_html(), unsafe_allow_html=True)
        with c2:
            page = st.segmented_control(
                "Halaman",
                options=["Deteksi", "Evaluasi"],
                default="Evaluasi",
                required=True,
                key="page",
                label_visibility="collapsed",
                width="content",
            )
        with c3:
            st.markdown(
                f'<div class="nav-right"><span class="chip-plain">{DEVICE_LABEL}</span></div>',
                unsafe_allow_html=True,
            )
    page = page or "Evaluasi"

    a_key, comp_key = render_title_row("Deteksi" if page == "Deteksi" else "Evaluasi")

    if page == "Deteksi":
        render_detection(a_key, comp_key)
    else:
        render_evaluation(a_key, comp_key)


if __name__ == "__main__":
    main()
