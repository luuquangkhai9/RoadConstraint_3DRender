"""Mask mặt đường (SegFormer-Cityscapes, lớp `road`) cho mọi ảnh camera của một sequence PandaSet, dùng cho thí nghiệm E2
(giám sát độ sâu mặt đường bằng D*). Chạy bằng Python mặc định của Kaggle (có torch + transformers):

    python road_masks.py --data /tmp/data/pandaset --seq 084 --out /tmp/road_masks_084.npz

Mask được lấy mẫu ở tâm khối ds x ds của ảnh gốc (hàng ds*i + ds//2, cột ds*j + ds//2), khớp với cách splatad_e2.py
tính D* (tia qua tâm khối). Khoá trong file npz: "<camera>__<số frame>", ví dụ "front_camera__00".
Chỉ giữ pixel có độ tin cậy >= --conf, rồi co mask --erode ô (bỏ mép đường: vỉa hè, chân xe, lề cỏ).
--preview: ảnh 3 ô (ảnh gốc | segment map đủ lớp | mask đường được dùng) ở frame đầu và giữa của mỗi camera.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_regions import Segmenter  # noqa: E402

# bảng màu Cityscapes chuẩn (19 lớp, theo thứ tự id của SegFormer-Cityscapes)
CS_COLORS = np.array([[128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153], [153, 153, 153],
                      [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
                      [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32]],
                     np.uint8)


def save_preview(path, img, lab, conf, m, seg, ds, conf_thr, title):
    """3 ô: ảnh gốc | segment map đầy đủ (màu Cityscapes, chú thích các lớp chiếm nhiều nhất) | mask đường được dùng
    (sau ngưỡng tin cậy + co mép; mỗi chấm = 1 pixel tính loss ở độ phân giải /ds)."""
    from PIL import ImageDraw, ImageFont
    H, W = img.shape[:2]
    try:
        import matplotlib
        fnt = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), max(22, W // 40))
    except Exception:       # noqa: BLE001
        fnt = ImageFont.load_default()
    names = getattr(getattr(seg, "model", None), "config", None)
    names = {int(k): v for k, v in names.id2label.items()} if names is not None else {}
    rgb = (img * 255).astype(np.uint8)
    col = CS_COLORS[np.clip(lab, 0, len(CS_COLORS) - 1)]
    segimg = (0.35 * rgb + 0.65 * col).astype(np.uint8)
    road_full = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
    used = rgb.copy()
    used[road_full] = (0.45 * used[road_full] + 0.55 * np.array([30, 80, 255])).astype(np.uint8)
    low = (lab == seg.road_id) & (conf < conf_thr)
    used[low] = (0.45 * used[low] + 0.55 * np.array([255, 160, 0])).astype(np.uint8)
    tiles = []
    for t, txt in ((rgb, f"{title}: ảnh gốc"), (segimg, "segment map SegFormer-Cityscapes (đủ lớp)"),
                   (used, f"mask đường dùng cho E2/E3 (xanh); cam = đường nhưng tin cậy < {conf_thr}")):
        im = Image.fromarray(t)
        dr = ImageDraw.Draw(im)
        fs = getattr(fnt, "size", 22)
        dr.rectangle((0, 0, W, int(fs * 1.5)), fill=(0, 0, 0))
        dr.text((8, int(fs * 0.2)), txt, font=fnt, fill=(255, 255, 0))
        tiles.append(im)
    seg_tile = tiles[1]
    dr = ImageDraw.Draw(seg_tile)
    ids, cnt = np.unique(lab, return_counts=True)
    for j, i in enumerate(ids[np.argsort(-cnt)][:8]):
        fs = getattr(fnt, "size", 22)
        y = int(fs * 1.8) + int(fs * 1.35) * j
        dr.rectangle((8, y, 8 + fs, y + fs), fill=tuple(int(c) for c in CS_COLORS[min(int(i), len(CS_COLORS) - 1)]))
        dr.text((16 + fs, y), f"{names.get(int(i), i)} {100 * cnt[ids == i][0] / lab.size:.0f}%", font=fnt, fill=(255, 255, 255))
    out = Image.new("RGB", (3 * W, H))
    for j, t in enumerate(tiles):
        out.paste(t, (j * W, 0))
    out.reduce(2).save(path, quality=88)


CAMERAS = ["front_camera", "front_left_camera", "front_right_camera", "left_camera", "right_camera", "back_camera"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="Thư mục chứa các sequence PandaSet (…/pandaset)")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--cameras", nargs="+", default=CAMERAS)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ds", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.7)
    ap.add_argument("--erode", type=int, default=1, help="Số ô (ở độ phân giải /ds) co mask lại")
    ap.add_argument("--preview", type=Path, default=None, help="Thư mục lưu vài ảnh minh hoạ mask")
    a = ap.parse_args()
    from scipy import ndimage

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seg = Segmenter(dev)
    masks, stats, t0 = {}, {}, time.time()
    for cam in a.cameras:
        files = sorted(glob.glob(str(a.data / a.seq / "camera" / cam / "*.jpg")))
        if not files:
            print(f"BỎ QUA {cam}: không có ảnh trong {a.data / a.seq / 'camera' / cam}")
            continue
        fr = []
        for k, f in enumerate(files):
            img = np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
            lab, conf = seg(img)
            road = (lab == seg.road_id) & (conf >= a.conf)
            o = a.ds // 2
            m = road[o::a.ds, o::a.ds]
            if a.erode > 0:
                m = ndimage.binary_erosion(m, iterations=a.erode, border_value=1)
            masks[f"{cam}__{Path(f).stem}"] = m
            fr.append(float(m.mean()))
            if a.preview is not None and k in (0, len(files) // 2):
                a.preview.mkdir(parents=True, exist_ok=True)
                save_preview(a.preview / f"{cam}_{Path(f).stem}.jpg", img, lab, conf, m, seg, a.ds, a.conf,
                             f"{cam} {Path(f).stem}")
        stats[cam] = {"frames": len(files), "road_frac_mean": float(np.mean(fr))}
        print(f"{cam}: {len(files)} ảnh, mask đường trung bình {100 * np.mean(fr):.1f}% ảnh ({time.time() - t0:.0f}s)",
              flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **masks)
    a.out.with_suffix(".json").write_text(json.dumps({"ds": a.ds, "conf": a.conf, "erode": a.erode, "cameras": stats},
                                                     indent=1))
    print(f"Đã ghi {len(masks)} mask -> {a.out}")


if __name__ == "__main__":
    main()
