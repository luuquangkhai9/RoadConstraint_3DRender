"""Bước C: đánh giá chất lượng render của SplatAD trong vùng NGƯỜI và vùng ĐƯỜNG, rồi đánh dấu scene có vấn đề.

Input: thư mục do `render_eval.py` tạo cho từng scene (dùng pipeline eval của neurad-studio):
    <scene_dir>/fid/gt_rgb/000000.png         ảnh thật (frame eval, không dùng khi train)
    <scene_dir>/fid/pred_rgb/000000.png       ảnh SplatAD render cùng góc nhìn
    <scene_dir>/fid/lane_shift_2/000000.png   (tuỳ chọn) render khi dịch ngang 2 m, KHÔNG có ảnh thật
    <scene_dir>/fid/lane_shift_3/000000.png   (tuỳ chọn) dịch 3 m

Cách làm:
  1. Phân đoạn ngữ nghĩa ảnh thật bằng SegFormer (Cityscapes) -> mask người (person + rider) và mask đường (road).
  2. Trong từng mask: PSNR, SSIM giữa ảnh render và ảnh thật.
  3. Phân đoạn cả ảnh render -> IoU mask người/đường giữa render và thật
     (người bị mờ / biến mất / bóng ma -> IoU người thấp).
  4. Ảnh dịch làn: độ tin cậy (softmax) của SegFormer trên vùng đường giảm bao nhiêu so với không dịch
     (đường bị vỡ, vạch kẻ nhoè -> độ tin cậy giảm).
  5. Gắn cờ scene theo ngưỡng (chỉnh được) và xuất ảnh ví dụ xấu nhất.

Chạy (môi trường có torch + transformers + scikit-image, ví dụ Python mặc định của Kaggle):
    python eval_regions.py --scenes /kaggle/working/splatad_eval/* --out /kaggle/working/region_report
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity

SEG_MODEL = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Segmenter:
    def __init__(self, device, seg_width=1024):
        from transformers import SegformerForSemanticSegmentation
        self.model = SegformerForSemanticSegmentation.from_pretrained(SEG_MODEL).to(device).eval()
        self.device, self.seg_width = device, seg_width
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.person_ids = [lab[n] for n in ("person", "rider") if n in lab]
        self.road_id = lab["road"]

    @torch.no_grad()
    def __call__(self, img: np.ndarray):
        """img: H×W×3 float [0,1] -> (nhãn H×W, độ tin cậy H×W)"""
        H, W = img.shape[:2]
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float()
        s = self.seg_width / W
        x = F.interpolate(x, size=(round(H * s), self.seg_width), mode="bilinear", align_corners=False)
        x = ((x - MEAN) / STD).to(self.device)
        logits = self.model(pixel_values=x).logits
        prob = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False).softmax(1)[0]
        conf, lab = prob.max(0)
        return lab.cpu().numpy(), conf.cpu().numpy()


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def psnr_masked(a, b, m):
    if m is not None and m.sum() == 0:
        return np.nan
    d = (a - b) ** 2
    mse = d.mean() if m is None else d[m].mean()
    return float(10 * np.log10(1.0 / max(mse, 1e-10)))


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def save_example(path, gt, pred, mask, title_mask_color):
    """GT | render | |sai số|×3, vùng mask được viền màu."""
    err = np.clip(np.abs(gt - pred).mean(2, keepdims=True).repeat(3, 2) * 3, 0, 1)
    over = gt.copy()
    over[mask] = 0.5 * over[mask] + 0.5 * np.array(title_mask_color)
    row = np.concatenate([over, pred, err], 1)
    h, w = row.shape[:2]
    im = Image.fromarray((row * 255).astype(np.uint8))
    if w > 2400:
        im = im.resize((2400, int(h * 2400 / w)))
    im.save(path, quality=90)


def eval_scene(scene_dir, seg, a, out_dir):
    name = os.path.basename(os.path.normpath(scene_dir))
    gt_dir, pred_dir = os.path.join(scene_dir, a.gt_sub), os.path.join(scene_dir, a.pred_sub)
    files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(gt_dir, "*.png")))
    files = [f for f in files if os.path.exists(os.path.join(pred_dir, f))]
    if a.max_images and len(files) > a.max_images:
        files = files[:: int(np.ceil(len(files) / a.max_images))]
    if not files:
        print(f"[{name}] không thấy cặp ảnh trong {gt_dir} / {pred_dir}")
        return None, None
    print(f"[{name}] {len(files)} cặp ảnh", flush=True)

    rows, road_conf0 = [], {}
    for f in files:
        gt, pred = load(os.path.join(gt_dir, f)), load(os.path.join(pred_dir, f))
        if gt.shape != pred.shape:
            pred = np.asarray(Image.fromarray((pred * 255).astype(np.uint8)).resize(gt.shape[1::-1]), np.float32) / 255
        lab_gt, _ = seg(gt)
        lab_pr, conf_pr = seg(pred)
        m_person = np.isin(lab_gt, seg.person_ids)
        m_road = lab_gt == seg.road_id
        _, ssim_map = structural_similarity(gt, pred, channel_axis=2, data_range=1.0, full=True)
        ssim_map = ssim_map.mean(2)
        n_p, n_r = int(m_person.sum()), int(m_road.sum())
        pr_road = lab_pr == seg.road_id
        road_conf0[f] = float(conf_pr[pr_road].mean()) if pr_road.any() else np.nan
        rows.append({
            "scene": name, "image": f,
            "person_px": n_p, "road_px": n_r,
            "psnr_full": psnr_masked(gt, pred, None),
            "ssim_full": float(ssim_map.mean()),
            "psnr_person": psnr_masked(gt, pred, m_person) if n_p >= a.min_person_px else np.nan,
            "ssim_person": float(ssim_map[m_person].mean()) if n_p >= a.min_person_px else np.nan,
            "iou_person": iou(m_person, np.isin(lab_pr, seg.person_ids)) if n_p >= a.min_person_px else np.nan,
            "psnr_road": psnr_masked(gt, pred, m_road) if n_r >= a.min_road_px else np.nan,
            "ssim_road": float(ssim_map[m_road].mean()) if n_r >= a.min_road_px else np.nan,
            "iou_road": iou(m_road, pr_road) if n_r >= a.min_road_px else np.nan,
            "road_conf_shift0": road_conf0[f],
        })
    df = pd.DataFrame(rows)

    # Ảnh dịch làn (không có ảnh thật): so độ tin cậy vùng đường với ảnh không dịch
    shift_cols = {}
    for sd in sorted(glob.glob(os.path.join(scene_dir, "fid", "lane_shift_*"))):
        k = os.path.basename(sd).replace("lane_shift_", "")
        confs, fracs = [], []
        for f in files:
            p = os.path.join(sd, f)
            if not os.path.exists(p):
                continue
            lab, conf = seg(load(p))
            m = lab == seg.road_id
            confs.append(float(conf[m].mean()) if m.any() else np.nan)
            fracs.append(float(m.mean()))
        if confs:
            shift_cols[f"road_conf_shift{k}"] = float(np.nanmean(confs))
            shift_cols[f"road_frac_shift{k}"] = float(np.nanmean(fracs))

    s = {
        "scene": name, "n_images": len(df),
        "n_img_with_person": int(df["psnr_person"].notna().sum()),
        **{c: float(df[c].mean()) for c in df.columns if c.startswith(("psnr_", "ssim_", "iou_"))},
        "road_conf_shift0": float(df["road_conf_shift0"].mean()),
        **shift_cols,
    }
    s["person_gap_db"] = s["psnr_full"] - s["psnr_person"]
    s["road_gap_db"] = s["psnr_full"] - s["psnr_road"]
    worst_shift = max((k for k in shift_cols if k.startswith("road_conf_shift")), default=None)
    s["road_conf_drop_laneshift"] = s["road_conf_shift0"] - shift_cols[worst_shift] if worst_shift else np.nan

    # Ảnh minh hoạ xấu nhất
    ex_dir = os.path.join(out_dir, name)
    os.makedirs(ex_dir, exist_ok=True)
    for key, col, color in (("person", "psnr_person", (1, 0, 0)), ("road", "psnr_road", (0, 0, 1))):
        for _, r in df.dropna(subset=[col]).nsmallest(a.n_examples, col).iterrows():
            gt, pred = load(os.path.join(gt_dir, r.image)), load(os.path.join(pred_dir, r.image))
            lab_gt, _ = seg(gt)
            m = np.isin(lab_gt, seg.person_ids) if key == "person" else lab_gt == seg.road_id
            save_example(os.path.join(ex_dir, f"worst_{key}_{r.image[:-4]}_psnr{r[col]:.1f}.jpg"), gt, pred, m, color)
    return s, df


def main():
    try:  # console Windows mặc định không in được tiếng Việt
        import sys
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="+", required=True, help="Các thư mục output của render_eval.py (mỗi scene 1 thư mục)")
    ap.add_argument("--out", default="region_report")
    ap.add_argument("--gt_sub", default="fid/gt_rgb")
    ap.add_argument("--pred_sub", default="fid/pred_rgb")
    ap.add_argument("--max_images", type=int, default=0, help="Giới hạn số ảnh mỗi scene (0 = tất cả)")
    ap.add_argument("--min_person_px", type=int, default=400, help="Bỏ ảnh có vùng người quá nhỏ")
    ap.add_argument("--min_road_px", type=int, default=20000)
    ap.add_argument("--n_examples", type=int, default=3)
    ap.add_argument("--recompute", action="store_true", help="Bỏ qua kết quả đã lưu, tính lại")
    # Ngưỡng gắn cờ (heuristic, nên hiệu chỉnh bằng 1 scene 'dễ' làm đối chứng)
    ap.add_argument("--person_gap_db", type=float, default=4.0, help="PSNR toàn ảnh - PSNR vùng người > ngưỡng")
    ap.add_argument("--person_iou", type=float, default=0.5, help="IoU mask người render vs thật < ngưỡng")
    ap.add_argument("--road_gap_db", type=float, default=2.0)
    ap.add_argument("--road_iou", type=float, default=0.85)
    ap.add_argument("--road_conf_drop", type=float, default=0.05, help="Độ tin cậy vùng đường giảm khi dịch làn > ngưỡng")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seg = None
    summaries, per_image = [], []
    for sd in a.scenes:
        name = os.path.basename(os.path.normpath(sd))
        cache_s = os.path.join(a.out, name, "summary.json")
        cache_i = os.path.join(a.out, name, "per_image.csv")
        # Đã đánh giá trước đó (ảnh PNG có thể đã bị xoá cho đỡ tốn đĩa) -> dùng lại
        if os.path.exists(cache_s) and not a.recompute:
            with open(cache_s) as f:
                summaries.append(json.load(f))
            per_image.append(pd.read_csv(cache_i))
            print(f"[{name}] dùng kết quả đã lưu ở {cache_s}")
            continue
        if not os.path.isdir(sd):
            print(f"[{name}] không có thư mục {sd}, bỏ qua")
            continue
        if seg is None:
            seg = Segmenter(device)
        s, df = eval_scene(sd, seg, a, a.out)
        if s:
            with open(cache_s, "w") as f:
                json.dump(s, f, indent=2)
            df.to_csv(cache_i, index=False)
            summaries.append(s)
            per_image.append(df)

    if not summaries:
        print("Không có scene nào hợp lệ.")
        return
    S = pd.DataFrame(summaries)
    S["flag_person"] = (S["person_gap_db"] > a.person_gap_db) | (S["iou_person"] < a.person_iou)
    S["flag_road"] = (S["road_gap_db"] > a.road_gap_db) | (S["iou_road"] < a.road_iou) | (S["road_conf_drop_laneshift"] > a.road_conf_drop)
    S = S.sort_values(["flag_person", "flag_road", "person_gap_db"], ascending=False)
    S.round(4).to_csv(os.path.join(a.out, "scene_summary.csv"), index=False)
    pd.concat(per_image).round(4).to_csv(os.path.join(a.out, "per_image.csv"), index=False)
    with open(os.path.join(a.out, "thresholds.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    cols = ["scene", "psnr_full", "psnr_person", "iou_person", "psnr_road", "iou_road",
            "road_conf_drop_laneshift", "flag_person", "flag_road"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n", S[[c for c in cols if c in S]].round(3).to_string(index=False))
    print(f"\nScene có vấn đề về NGƯỜI: {S.loc[S.flag_person, 'scene'].tolist()}")
    print(f"Scene có vấn đề về ĐƯỜNG: {S.loc[S.flag_road, 'scene'].tolist()}")
    print(f"Báo cáo + ảnh minh hoạ: {a.out}/")


if __name__ == "__main__":
    main()
