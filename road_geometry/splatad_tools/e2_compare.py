"""So sánh các lần chạy (SplatAD gốc, E0', E2, ...) trên cùng phép đo của ground_report.py + metric ảnh của render_eval.py.

    python e2_compare.py --run base=/kaggle/working/e2_084/diag/base --run e2=/kaggle/working/e2_084/diag/e2 \
        --metrics base=.../metrics.json --metrics e2=.../metrics.json --e2log e2=.../e2_log.jsonl \
        --base base --out /kaggle/working/e2_084/compare

Mỗi --run trỏ tới thư mục ra của ground_report.py (có summary.csv, summary.json). Mọi lần chạy phải được đo với cùng
bản đồ độ cao (ground_probe.py --map-split eval: dựng từ lidar EVAL, độc lập với D* mà E2 dùng khi train) và cùng frame.

Ra: compare.md (bảng + kết luận theo tiêu chí đặt trước, docs/03 mục 5.5), compare.csv, compare_bad_rate.png, e2_training.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NEAR = ("0-5m", "5-10m")
BINS = ("0-5m", "5-10m", "10-20m", "20-40m")
COLORS = ["#7f7f7f", "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]


def kv(items):
    out = {}
    for s in items or []:
        k, v = s.split("=", 1)
        out[k] = Path(v)
    return out


def wavg(df, col, bins):
    d = df[df["dist"].isin(bins)]
    if d.empty or col not in d:
        return np.nan
    return float(np.average(d[col], weights=d["n_px"]))


def load_metrics(p):
    if p is None or not p.exists():
        return {}
    m = json.loads(p.read_text())
    m = m.get("metrics", m.get("results", m))     # render_eval.py: {"metrics": {...}}; ns-eval: {"results": {...}}
    return {k: float(v) for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def pct(x):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def num(x, f="{:.2f}"):
    return "—" if x is None or not np.isfinite(x) else f.format(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="nhãn=thư mục ra của ground_report.py")
    ap.add_argument("--metrics", action="append", default=[], help="nhãn=metrics.json của render_eval.py")
    ap.add_argument("--e2log", action="append", default=[], help="nhãn=e2_log.jsonl")
    ap.add_argument("--base", default=None, help="nhãn của lần chạy gốc (để tính chênh lệch)")
    ap.add_argument("--frames", default="eval", choices=["all", "train", "eval"])
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs, mets, logs = kv(a.run), kv(a.metrics), kv(a.e2log)
    labels = list(runs)
    base = a.base if a.base in runs else labels[0]

    S, J = {}, {}
    for lb, d in runs.items():
        s = pd.read_csv(d / "summary.csv")
        fr = a.frames if (s["frames"] == a.frames).any() else "all"
        S[lb] = s[s["frames"] == fr].copy()
        J[lb] = json.loads((d / "summary.json").read_text())
    cams = [c for c in dict.fromkeys(S[base]["camera"]) if all(c in set(S[lb]["camera"]) for lb in labels)]

    # ---- bảng dài
    rows = []
    for lb in labels:
        for _, r in S[lb].iterrows():
            rows.append({"run": lb, "camera": r["camera"], "dist": r["dist"], "n_px": r["n_px"], "ed_bad": r["ed_bad"],
                         "ed_far": r["ed_far"], "ed_medrel": r["ed_medrel"], "hole_rate": r["hole_rate"],
                         "ug_share_mean": r["ug_share_mean"], "ed_ab_bad": r["ed_ab_bad"]})
    long = pd.DataFrame(rows)
    long.to_csv(a.out / "compare.csv", index=False)

    L = [f"# So sánh mặt đường gần xe: {', '.join(labels)} (gốc = `{base}`)", "",
         f"Frame: **{a.frames}**. Độ sâu thật D\\* = tia camera cắt bản đồ độ cao "
         f"(dựng từ lidar `{J[base]['gaussians'].get('ground_map', {}).get('map_split', '?')}`).", ""]

    # ---- 1. độ sâu mặt đường 0-10 m
    L += ["## 1. Độ sâu mặt đường 0–10 m (ED = độ sâu SplatAD)", "",
          "| camera | " + " | ".join(f"{lb}: sai >15%" for lb in labels) + " | "
          + " | ".join(f"{lb}: báo xa ≥1,5×" for lb in labels) + " | "
          + " | ".join(f"{lb}: phần độ đục dưới đất" for lb in labels) + " |",
          "|---|" + "---|" * (3 * len(labels))]
    near = {}
    for c in cams:
        vals = {lb: {k: wavg(S[lb][S[lb]["camera"] == c], k, NEAR) for k in ("ed_bad", "ed_far", "ug_share_mean")}
                for lb in labels}
        near[c] = vals
        L.append(f"| {c} | " + " | ".join(pct(vals[lb]["ed_bad"]) for lb in labels) + " | "
                 + " | ".join(pct(vals[lb]["ed_far"]) for lb in labels) + " | "
                 + " | ".join(pct(vals[lb]["ug_share_mean"]) for lb in labels) + " |")
    L.append("")

    # ---- 2. theo khoảng cách
    L += ["## 2. Tỉ lệ pixel đường sai >15% theo khoảng cách", "",
          "| camera | khoảng cách | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]
    for c in cams:
        for bn in BINS:
            v = []
            for lb in labels:
                d = S[lb][(S[lb]["camera"] == c) & (S[lb]["dist"] == bn)]
                v.append(pct(float(d["ed_bad"].iloc[0])) if len(d) else "—")
            if any(x != "—" for x in v):
                L.append(f"| {c} | {bn} | " + " | ".join(v) + " |")
    L.append("")

    # ---- 3. ảnh
    L += ["## 3. Chất lượng ảnh", "", "PSNR (dB) trên các frame đã đo, toàn ảnh / vùng đường:", "",
          "| camera | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    psnr = {lb: {c["camera"]: c["psnr"] for c in J[lb]["cameras"]} for lb in labels}
    for c in cams:
        L.append(f"| {c} | " + " | ".join(
            f"{num(psnr[lb].get(c, {}).get('full', np.nan))} / {num(psnr[lb].get(c, {}).get('road', np.nan))}"
            for lb in labels) + " |")
    M = {lb: load_metrics(mets.get(lb)) for lb in labels}
    keys = [k for k in M[base] if all(k in M[lb] for lb in labels)] if M[base] else []
    keys = [k for k in keys if not k.endswith("_std") and "num_rays" not in k and "time" not in k.lower()]
    if keys:
        L += ["", "Toàn bộ ảnh eval (render_eval.py, mọi camera):", "",
              "| metric | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        for k in sorted(keys):
            L.append(f"| {k} | " + " | ".join(num(M[lb][k], "{:.4g}") for lb in labels) + " |")
    L.append("")

    # ---- 4. Gaussian
    L += ["## 4. Gaussian", "", "| | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]

    def g(lb, *path):
        x = J[lb]["gaussians"]
        for p in path:
            x = x.get(p, {}) if isinstance(x, dict) else {}
        return x if isinstance(x, (int, float)) else np.nan

    for name, path, f in (("tổng số Gaussian", ("n_gaussians",), "{:,.0f}"),
                          ("dưới đất > 0,5 m", ("underground_all", "n"), "{:,.0f}"),
                          ("phần độ đục quanh quỹ đạo do Gaussian dưới đất", ("underground_opacity_share_near_traj",), None),
                          ("lớp sát đất (±0,3 m): số Gaussian", ("ground_layer_near_traj", "n"), "{:,.0f}"),
                          ("lớp sát đất: độ đục trung vị", ("ground_layer_near_traj", "opacity", "p50"), "{:.3f}"),
                          ("lớp sát đất: cạnh dài trung vị (m)", ("ground_layer_near_traj", "s_max_m", "p50"), "{:.3f}")):
        L.append(f"| {name} | " + " | ".join(pct(g(lb, *path)) if f is None else num(g(lb, *path), f)
                                              for lb in labels) + " |")
    L.append("")

    # ---- 5. kết luận theo tiêu chí đặt trước (docs/03 mục 5.5)
    L += ["## 5. Kết luận theo tiêu chí đặt trước (docs/03 mục 5.5)", ""]
    for lb in labels:
        if lb == base:
            continue
        L.append(f"### `{lb}` so với `{base}`")
        for c in cams:
            b0, b1 = near[c][base]["ed_bad"], near[c][lb]["ed_bad"]
            f0, f1 = near[c][base]["ed_far"], near[c][lb]["ed_far"]
            ok = np.isfinite(b0) and np.isfinite(b1) and b1 <= 0.5 * b0
            L.append(f"- {c}: pixel sai 0–10 m {pct(b0)} → {pct(b1)}, mảng sáng {pct(f0)} → {pct(f1)} → "
                     + ("**đạt** (giảm ≥ một nửa)" if ok else "chưa đạt (cần giảm ≥ một nửa)"))
        for c in cams:
            d = psnr[lb].get(c, {}).get("full", np.nan) - psnr[base].get(c, {}).get("full", np.nan)
            if np.isfinite(d) and d < -0.3:
                L.append(f"- {c}: PSNR giảm {-d:.2f} dB (> 0,3 dB) → **ảnh xấu đi**")
        for k in ("psnr", "ssim", "lpips"):
            kk = next((x for x in keys if x.lower() == k or x.lower().endswith("/" + k) or x.lower() == f"{k}_mean"), None)
            if kk:
                L.append(f"- {kk} toàn bộ ảnh eval: {num(M[base][kk], '{:.4f}')} → {num(M[lb][kk], '{:.4f}')}")
        L.append("")
    (a.out / "compare.md").write_text("\n".join(L), encoding="utf-8")

    # ---- hình: tỉ lệ sai theo khoảng cách
    fig, axes = plt.subplots(2, len(cams), figsize=(5.2 * len(cams), 7.5), squeeze=False)
    wbar = 0.8 / len(labels)
    for j, c in enumerate(cams):
        for i, (col, title) in enumerate((("ed_bad", "sai > 15%"), ("ed_far", "báo xa ≥ 1,5× (mảng sáng)"))):
            ax = axes[i, j]
            for k, lb in enumerate(labels):
                d = S[lb][S[lb]["camera"] == c].set_index("dist")
                ys = [100 * d[col].get(bn, np.nan) for bn in BINS]
                ax.bar(np.arange(len(BINS)) + (k - (len(labels) - 1) / 2) * wbar, ys, wbar, label=lb,
                       color=COLORS[k % len(COLORS)])
            ax.set_xticks(range(len(BINS)), BINS)
            ax.set_ylim(0, 100)
            ax.set_title(f"{c}: {title}")
            ax.set_ylabel("%")
            ax.grid(axis="y", alpha=0.3)
            if i == 0 and j == 0:
                ax.legend()
    fig.tight_layout()
    fig.savefig(a.out / "compare_bad_rate.png", dpi=110)
    plt.close(fig)

    # ---- hình: log huấn luyện E2
    if logs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for k, (lb, p) in enumerate(logs.items()):
            if not p.exists():
                continue
            r = pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])
            if r.empty or "medrel" not in r:      # run không có loss độ sâu (vd. e3_nd) -> log chỉ có số liệu E3
                continue
            r = r.dropna(subset=["medrel"])
            axes[0].plot(r["step"], 100 * r["medrel"], label=lb, color=COLORS[(k + 1) % len(COLORS)])
            axes[1].plot(r["step"], 100 * r["far"], label=lb, color=COLORS[(k + 1) % len(COLORS)])
        axes[0].set_title("Ảnh train: sai số tương đối trung vị ED vs D* (%)")
        axes[1].set_title("Ảnh train: % pixel đường báo xa ≥ 1,5×")
        for ax in axes:
            ax.set_xlabel("bước")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(a.out / "e2_training.png", dpi=110)
        plt.close(fig)
    print("\n".join(L))
    print(f"\nĐã ghi {a.out}")


if __name__ == "__main__":
    main()
