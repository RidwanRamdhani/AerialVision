from pathlib import Path
import gc

import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
SARD_TEST_DIR = ROOT / "datasets" / "sard" / "test" / "images"
C2A_TEST_TXT = ROOT / "datasets" / "thunderstruck" / "c2a_clean_human" / "test.txt"
C2A_LBL_DIR = ROOT / "datasets" / "thunderstruck" / "c2a_clean_pose" / "test" / "labels"

OUT_DIR = ROOT / "runs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_SARD_CSV = OUT_DIR / "recall_50_sard_test_and_c2a_test_sard_test.csv"
OUT_C2A_CSV = OUT_DIR / "recall_50_sard_test_and_c2a_test_c2a_clean_test.csv"

IMGSZ = 640
CONF = 0.25
IOU_MATCH = 0.50
BATCH_SIZE = 8
IMG_EXTS = {".jpg", ".jpeg", ".png"}

BUCKET_ORDER = [
    "Large, non-round",
    "Large, round",
    "Medium, non-round",
    "Medium, round",
    "Small, non-round",
    "Small, round",
]

# Format: (nama_kolom, path_weight, is_coco_pretrained)
MODELS = [
    ("Exp1", ROOT / "yolov8s.pt", True),
    ("Exp2", ROOT / "Model V1" / "Exp2_Finetuned_Pretrained" / "weights" / "best.pt", False),
    ("Exp3", ROOT / "Model V1" / "Exp3_Ciccone_P2_PBFPN" / "weights" / "best.pt", False),
    ("Exp4", ROOT / "Model V1" / "Exp4_Zhao_ProxyVis_TL" / "weights" / "best.pt", False),
    ("Exp5", ROOT / "Model V1" / "Exp5_Ciccone_Zhao_TL" / "weights" / "best.pt", False),
    ("ModelA", ROOT / "Model V2" / "ModelA_Stage2_Mixed" / "weights" / "best.pt", False),
    ("ModelB", ROOT / "Model V2" / "ModelB_Stage2_Mixed" / "weights" / "best.pt", False),
]


def box_iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def evaluate_size_round(img_paths, label_fn, dataset_name):
    records = []
    buckets = []

    for img_p in img_paths:
        with Image.open(img_p) as im:
            w_img, h_img = im.size
        scale = min(IMGSZ / w_img, IMGSZ / h_img)

        lbl_p = label_fn(img_p)
        boxes = []
        if lbl_p.exists():
            text = lbl_p.read_text().strip()
            if text:
                for line in text.splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    xc, yc, bw, bh = map(float, parts[1:5])
                    pw, ph = bw * w_img, bh * h_img
                    boxes.append([
                        (xc - bw / 2) * w_img,
                        (yc - bh / 2) * h_img,
                        (xc + bw / 2) * w_img,
                        (yc + bh / 2) * h_img,
                    ])
                    ar = ph / max(pw, 1e-6)
                    shape = "round" if (0.67 < ar < 1.50) else "non-round"
                    area_640 = (pw * scale) * (ph * scale)
                    if area_640 < 32**2:
                        size = "Small"
                    elif area_640 < 96**2:
                        size = "Medium"
                    else:
                        size = "Large"
                    buckets.append(f"{size}, {shape}")

        gt_arr = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
        records.append((str(img_p), gt_arr))

    gt_df = pd.DataFrame({"Ukuran dan bentuk": buckets})
    counts = gt_df["Ukuran dan bentuk"].value_counts().reindex(BUCKET_ORDER, fill_value=0)
    result_df = pd.DataFrame({"n GT": counts.astype(int)}, index=BUCKET_ORDER)
    result_df.index.name = "Ukuran dan bentuk"

    paths = [r[0] for r in records]
    device = 0 if torch.cuda.is_available() else "cpu"

    for name, weight_path, is_coco in MODELS:
        # Exp1 memakai yolov8s.pt COCO yang otomatis diunduh jika belum ada di root
        if weight_path.exists():
            model_src = str(weight_path)
        elif is_coco:
            model_src = "yolov8s.pt"
        else:
            raise FileNotFoundError(f"Bobot {name} tidak ditemukan: {weight_path}")
        model = YOLO(model_src)
        hits = np.zeros(len(gt_df), dtype=bool)
        offset = 0

        for i in range(0, len(paths), BATCH_SIZE):
            preds = model.predict(
                paths[i : i + BATCH_SIZE],
                imgsz=IMGSZ,
                conf=CONF,
                iou=0.6,
                max_det=300,
                classes=[0] if is_coco else None,
                device=device,
                verbose=False,
            )
            for j, res in enumerate(preds):
                gt = records[i + j][1]
                n_gt = len(gt)
                if n_gt > 0 and res.boxes is not None and len(res.boxes) > 0:
                    pb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                    ps = res.boxes.conf.cpu().numpy().astype(np.float32)
                    pb = pb[np.argsort(-ps, kind="mergesort")]
                    iou_mat = box_iou_matrix(pb, gt)
                    used = np.zeros(n_gt, dtype=bool)
                    for pi in range(len(pb)):
                        best_g = int(np.argmax(iou_mat[pi]))
                        if iou_mat[pi, best_g] >= IOU_MATCH and not used[best_g]:
                            used[best_g] = True
                            hits[offset + best_g] = True
                offset += n_gt

        gt_df[name] = hits
        rec_by_bucket = gt_df.groupby("Ukuran dan bentuk")[name].mean().reindex(BUCKET_ORDER)
        result_df[name] = rec_by_bucket.round(3)
        print(f"Selesai {dataset_name} - {name}")

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result_df.reset_index()


def main():
    sard_imgs = sorted(
        p for p in SARD_TEST_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    c2a_imgs = [Path(line.strip()) for line in C2A_TEST_TXT.read_text().splitlines() if line.strip()]

    print(f"Total gambar SARD test: {len(sard_imgs)}")
    df_sard = evaluate_size_round(
        sard_imgs,
        lambda p: p.parent.parent / "labels" / f"{p.stem}.txt",
        "SARD test",
    )
    df_sard.to_csv(OUT_SARD_CSV, index=False)

    print(f"Total gambar C2A clean test: {len(c2a_imgs)}")
    df_c2a = evaluate_size_round(
        c2a_imgs,
        lambda p: C2A_LBL_DIR / f"{p.stem}.txt",
        "C2A clean test",
    )
    df_c2a.to_csv(OUT_C2A_CSV, index=False)

    print("\nRecall@50 SARD test:")
    print(df_sard.to_string(index=False))
    print(f"Disimpan ke: {OUT_SARD_CSV}")

    print("\nRecall@50 C2A clean test:")
    print(df_c2a.to_string(index=False))
    print(f"Disimpan ke: {OUT_C2A_CSV}")


if __name__ == "__main__":
    main()