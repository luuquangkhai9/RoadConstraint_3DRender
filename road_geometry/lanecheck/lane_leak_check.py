"""Trọng số tia ở pixel đường SAI độ sâu rơi vào LOẠI hạt nào? (không train lại)

Hỏi: ở r8, pixel sai (|ED - D*| / D* > 15%) có tâm trung bình nằm sâu dưới đất, hạt rất to, dù loss r8 đã làm hạt
"dưới đất trên ô đường" gần trong suốt. Vậy trọng số đang rơi vào hạt nào?

Chia mọi Gaussian TĨNH theo ĐÚNG định nghĩa loss r8 dùng (RoadPrior.on_road, prior mặt đường của chính model):
    mat_duong   trên ô đường (road > 0,5), tâm cách mặt đất -5 cm .. +30 cm
    duoi_dat    trên ô đường, tâm sâu hơn 5 cm dưới đất          (r8 phạt độ đục nhóm này)
    tren_cao    trên ô đường, tâm cao hơn 30 cm
    ngoai_duong có độ cao prior nhưng road <= 0,5 (vỉa hè, lề, đất trống, ...)
    ngoai_prior ô không có độ cao prior (ngoài lưới / ô trống)
mỗi loại tách thêm hẹp (trục lớn nhất <= 30 cm) / RONG (> 30 cm) -> 10 loại.
(Hạt động bị loại khỏi render như lane_center_check.py, nên ED ở đây = ED của riêng phần tĩnh.)

Mỗi pixel: render sum w, sum w z (z = độ sâu tâm trong camera), sum w dz (dz = tâm - mặt đất ngay dưới nó) cho từng
loại. Vì ED = sum_c sum w z / sum w, sai số tương đối tách đúng thành tổng các phần góp:
    gop_c = (sum_c w z - D* sum_c w) / (D* sum w)          (sum_c gop_c = (ED - D*) / D*)
In theo camera x dịch x SAI|ĐÚNG: % trọng số, phần góp vào sai số (điểm %), độ sâu TB so với mặt đất của từng loại.
Kèm bảng KHO HẠT (cả model): mỗi loại có bao nhiêu hạt, bao nhiêu hạt còn đục, bao nhiêu hạt rộng.

    python lane_leak_check.py --load-config <config.yml> --prior <road_prior.npz của model> --label r8 --out out/l_r8
           [--prior-ref road_prior.npz]   (so prior của model với prior r1)
Ra: groups.csv (tổng theo camera x dịch x dải x phần x lớp), inventory.csv, summary.txt
"""
import argparse
import csv
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BANDS = [("trai>3.4", -99.0, -3.4), ("trai0-3.4", -3.4, 0.0), ("phai0-3.4", 0.0, 3.4), ("phai3.4-7", 3.4, 7.0),
         ("phai>7", 7.0, 99.0)]
BASE = ["mat_duong", "duoi_dat", "tren_cao", "ngoai_duong", "ngoai_prior"]
CATS = [f"{b}_{w}" for b in BASE for w in ("hep", "RONG")]
NC = len(CATS)
WIDE = 0.30          # m, trục lớn nhất
DEEP = 0.05          # m, như --e3-deep-margin
BAND_UP = 0.30       # m, như --e3-band
CHUNK = 8            # số kênh mỗi lần render (gsplat đã chạy tốt với 7-8 kênh trong các phép đo trước)


def categorize(means, scales, ids, n_actors, rp, hm_eval, torch):
    """-> cat [N] (0..NC-1, -1 = hạt động), dz [N] (m, tâm - mặt đất: prior nếu có, không thì bản đồ lidar eval)."""
    h = rp.hm(means[:, 0], means[:, 1])
    r = torch.nan_to_num(rp.road_map(means[:, 0], means[:, 1]))
    he = hm_eval(means[:, 0], means[:, 1])
    hp_ok = torch.isfinite(h)
    dz = torch.where(hp_ok, means[:, 2] - h, means[:, 2] - he)
    dz = torch.nan_to_num(dz, nan=0.0)
    static = ids.reshape(-1) > n_actors - 0.5
    road = hp_ok & (r > 0.5)
    base = torch.full_like(dz, 4, dtype=torch.long)                     # ngoai_prior
    base = torch.where(hp_ok & ~road, torch.full_like(base, 3), base)   # ngoai_duong
    base = torch.where(road & (dz > BAND_UP), torch.full_like(base, 2), base)
    base = torch.where(road & (dz < -DEEP), torch.full_like(base, 1), base)
    base = torch.where(road & (dz >= -DEEP) & (dz <= BAND_UP), torch.full_like(base, 0), base)
    wide = scales.max(-1).values > WIDE
    cat = base * 2 + wide.long()
    cat = torch.where(static, cat, torch.full_like(cat, -1))
    return cat, dz


def render_cats(probe, cam, keep, rp, hm_eval, n_actors, ids, torch, inv_box):
    """Render 3*NC kênh: [sum w (NC), sum w z (NC), sum w dz (NC)] theo từng loại, chia thành nhiều lần render."""
    orig = probe.orig
    outs = []
    feats = {}

    for c0 in range(0, 3 * NC, CHUNK):
        box = {}

        def hooked(*args, **kw):
            if args or "means" not in kw:
                return orig(*args, **kw)
            if "cols" not in feats:
                m = kw["means"]
                vm = kw["viewmats"].reshape(-1, 4, 4)[0]
                zc = m @ vm[:3, :3].T[:, 2] + vm[2, 3]
                cat, dz = categorize(m, kw["scales"], ids, n_actors, rp, hm_eval, torch)
                oh = torch.zeros(m.shape[0], NC, device=m.device)
                ok = cat >= 0
                oh[ok, cat[ok]] = 1.0
                feats["cols"] = torch.cat([oh, oh * zc[:, None], oh * dz[:, None]], -1).float()
                if not inv_box:   # kho hạt: lấy một lần (Gaussian tĩnh không đổi theo frame)
                    op = kw["opacities"].reshape(-1)
                    smax = kw["scales"].max(-1).values
                    inv_box.update(cat=cat.cpu().numpy(), dz=dz.cpu().numpy(), op=op.detach().cpu().numpy(),
                                   smax=smax.cpu().numpy())
            cols = feats["cols"][:, c0:c0 + CHUNK]
            kw2 = dict(kw, colors=cols, render_mode="RGB", opacities=kw["opacities"] * keep)
            render, alpha, _ = orig(**kw2)
            box.update(render=render[0])
            raise type(probe)._Done()

        probe._run(cam, hooked)
        outs.append(box["render"])
    return torch.cat(outs, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True, type=Path)
    ap.add_argument("--prior", required=True, type=Path, help="road_prior.npz của CHÍNH model (như lúc train)")
    ap.add_argument("--prior-ref", type=Path, default=None, help="prior khác để so (vd. của r1)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--camera", nargs="+", default=["front_camera", "right_camera", "left_camera"])
    ap.add_argument("--shifts", type=float, nargs="+", default=[0, 3, -3], help="dương = hướng dịch làn của bộ eval")
    ap.add_argument("--split", choices=["all", "train", "eval"], default="eval")
    ap.add_argument("--ds", type=int, default=2)
    ap.add_argument("--dmin", type=float, default=1.0)
    ap.add_argument("--dmax", type=float, default=30.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--dstar-pose", choices=["viewmat", "c2w"], default="viewmat",
                    help="Pose tính D*: viewmat gsplat đã render (mặc định) / c2w dataset (cách đo trước 12/2026)")
    a = ap.parse_args()

    import torch
    from scipy.spatial import cKDTree
    from ground_probe import HeightMap, Probe, build_ground_map, ground_depth, pixel_rays, scan_points
    from render_depth import camera_frames, load_pipeline
    from splatad_e2 import load_road_prior

    pipeline = load_pipeline(a.load_config, None)
    model, dm = pipeline.model, pipeline.datamanager
    model.eval()
    dev = model.device
    a.out.mkdir(parents=True, exist_ok=True)
    rp = load_road_prior(a.prior, dev)
    L = [f"[{a.label}] Trọng số tia ở pixel đường theo LOẠI hạt (định nghĩa như loss r8, prior: {a.prior})"]
    if a.prior_ref is not None and a.prior_ref.exists():
        rq = load_road_prior(a.prior_ref, "cpu")
        same_grid = rq.Hm.shape == rp.Hm.shape and abs(rq.x0 - rp.x0) < 1e-6 and abs(rq.y0 - rp.y0) < 1e-6
        if same_grid:
            f1, f2 = np.isfinite(rp.Hm), np.isfinite(rq.Hm)
            both = f1 & f2
            dh = np.abs(rp.Hm[both] - rq.Hm[both])
            L.append(f"   So prior với {a.prior_ref}: ô có độ cao {f1.sum():,} / {f2.sum():,}, ô road khác nhau "
                     f"{int((rp.road[both] != rq.road[both]).sum()):,}, độ cao lệch >2 cm ở {int((dh > 0.02).sum()):,} ô")
        else:
            L.append(f"   So prior với {a.prior_ref}: KHÁC lưới (shape {rp.Hm.shape} vs {rq.Hm.shape})")
    print("\n".join(L), flush=True)

    train_scans, eval_scans = scan_points(dm.train_lidar_dataset), scan_points(dm.eval_lidar_dataset)
    traj = np.stack([s[2] for s in sorted(train_scans + eval_scans, key=lambda s: s[0])])
    cam_xy = [ds_.cameras.camera_to_worlds[:, :2, 3].numpy() for ds_ in (dm.train_dataset, dm.eval_dataset)]
    Hm, x0, y0, _ = build_ground_map(np.concatenate([s[1] for s in eval_scans]), np.concatenate([traj[:, :2]] + cam_xy),
                                     cell=0.5)
    hm = HeightMap(Hm, x0, y0, 0.5, dev)
    txy = traj[:, :2]
    tan = np.gradient(txy, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True).clip(1e-9)
    tree = cKDTree(txy)

    def lateral(gx, gy):
        p = np.stack([gx, gy], -1)
        _, i = tree.query(p)
        return ((p - txy[i]) * np.stack([tan[i, 1], -tan[i, 0]], -1)).sum(-1)

    ids = model.gauss_params["id"].detach().reshape(-1)
    n_actors = int(model.dynamic_actors.n_actors)
    keep = (ids > n_actors - 0.5).float()
    probe = Probe(model)
    shift_sign = dm.eval_lidar_dataset.metadata.get("lane_shift_sign", 1)
    print(f"lane_shift_sign = {shift_sign}: s > 0 là dịch sang {'TRÁI' if shift_sign < 0 else 'PHẢI'}", flush=True)
    inv = {}
    pools = {}     # key -> dict tổng
    chks = []

    for cam_name in a.camera:
        frames = [f for f in camera_frames(dm, cam_name) if a.split in ("all", f["split"])]
        if a.max_frames:
            frames = frames[:a.max_frames]
        t0 = time.time()
        print(f"\n=== [{a.label}] {cam_name}: {len(frames)} frame x dịch {a.shifts}", flush=True)
        for k, fr in enumerate(frames):
            dset, i = fr["_ds"], fr["idx"]
            cam = deepcopy(dset.cameras[i:i + 1]).to(dev)
            vel = cam.metadata["velocities"][0] if cam.metadata and "velocities" in cam.metadata else None
            if vel is None or float(vel.norm()) < 1e-3:
                vel = torch.tensor([1.0, 0.0, 0.0], device=dev)
            right = torch.cross(vel / vel.norm(), torch.tensor([0.0, 0.0, 1.0], device=dev), dim=0)
            for s in a.shifts:
                c = deepcopy(cam)
                if s:
                    c.camera_to_worlds[..., :2, 3] += s * shift_sign * right[:2]
                with torch.no_grad():
                    G = probe.geom(c, keep, None)
                    R = render_cats(probe, c, keep, rp, hm, n_actors, ids, torch, inv)
                    H, W = G["acc"].shape
                    scale = W / float(c.width.item())
                    K = torch.tensor([[float(c.fx) * scale, 0, float(c.cx) * scale],
                                      [0, float(c.fy) * scale, float(c.cy) * scale], [0, 0, 1]], device=dev)
                    c2w = probe.dstar_c2w(c, a.dstar_pose, G["vm"])
                    rays = pixel_rays(K, H, W, a.ds, dev)
                    dstar = ground_depth(hm, c2w, rays)
                    d = torch.stack([rays[..., 0], -rays[..., 1], -rays[..., 2]], -1) @ c2w[:3, :3].T
                    g = c2w[:3, 3] + torch.nan_to_num(dstar)[..., None] * d
                    sl = (slice(None, None, a.ds), slice(None, None, a.ds))
                    ed, acc, R = G["ed"][sl], G["acc"][sl], R[sl]
                    road = torch.isfinite(dstar) & (dstar >= a.dmin) & (dstar <= a.dmax)
                    road &= torch.nan_to_num(rp.road_map(g[..., 0], g[..., 1])) > 0.5
                    road &= torch.isfinite(ed) & (acc >= 0.5)
                    rm = road.cpu().numpy()
                    Rn = R.cpu().numpy()[rm].astype(np.float64)
                    ds_ = dstar.cpu().numpy()[rm].astype(np.float64)
                    ed_ = ed.cpu().numpy()[rm].astype(np.float64)
                    gg = g.cpu().numpy()[rm]
                    del G
                w, wz, wdz = Rn[:, :NC], Rn[:, NC:2 * NC], Rn[:, 2 * NC:]
                Wt = w.sum(1).clip(1e-8)
                ed_cat = wz.sum(1) / Wt
                chk = np.abs(ed_cat - ed_) / ed_
                chks.append(np.median(chk))
                if k == 0:
                    print(f"  [{cam_name} dịch {s:+g}] chk (ED tách theo loại vs ED) trung vị {100 * np.median(chk):.3f}%",
                          flush=True)
                share = w / Wt[:, None]
                gop = (wz - ds_[:, None] * w) / (ds_ * Wt)[:, None]
                rel = (ed_ - ds_) / ds_
                bad = np.abs(rel) > 0.15
                lat = lateral(gg[:, 0], gg[:, 1])
                part = "dau" if k < 4 else "sau"
                for bn, lo, hi in BANDS:
                    mb = (lat >= lo) & (lat < hi)
                    for cls, mc in (("SAI", bad), ("DUNG", ~bad)):
                        m_ = mb & mc
                        n = int(m_.sum())
                        if not n:
                            continue
                        p_ = pools.setdefault((cam_name, s, bn, part, cls), {
                            "n": 0, "rel": 0.0, "share": np.zeros(NC), "gop": np.zeros(NC), "wdz": np.zeros(NC)})
                        p_["n"] += n
                        p_["rel"] += float(rel[m_].sum())
                        p_["share"] += share[m_].sum(0)
                        p_["gop"] += gop[m_].sum(0)
                        p_["wdz"] += (wdz[m_] / Wt[m_, None]).sum(0)
            if k % 10 == 0 or k == len(frames) - 1:
                print(f"  {k + 1}/{len(frames)} frame, {time.time() - t0:.0f}s", flush=True)
    report(a, L, pools, inv, chks)


def report(a, L, pools, inv, chks):
    """Ghi groups.csv, inventory.csv, summary.txt từ các tổng đã gom."""
    # ---- bảng tổng theo camera x dịch x dải x phần x lớp
    rows = []
    for key, p_ in sorted(pools.items(), key=lambda kv: str(kv[0])):
        r = dict(zip(["camera", "shift", "band", "part", "cls"], key))
        r["n"], r["rel_sum"] = p_["n"], p_["rel"]
        for j, cn in enumerate(CATS):
            r[f"share_sum_{cn}"] = p_["share"][j]
            r[f"gop_sum_{cn}"] = p_["gop"][j]
            r[f"wdz_sum_{cn}"] = p_["wdz"][j]
        rows.append(r)
    with open(a.out / "groups.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    # ---- kho hạt
    cat, dz, op, smax = inv["cat"], inv["dz"], inv["op"], inv["smax"]
    inv_rows = []
    for j, cn in enumerate(CATS):
        m = cat == j
        o = op[m]
        inv_rows.append({"loai": cn, "n": int(m.sum()), "n_duc_0.1": int((o > 0.1).sum()),
                         "n_duc_0.5": int((o > 0.5).sum()), "op_tb": float(o.mean()) if m.any() else float("nan"),
                         "n_smax_gt1m_duc": int(((smax[m] > 1.0) & (o > 0.1)).sum()),
                         "dz_p50_cm": float(np.median(dz[m]) * 100) if m.any() else float("nan"),
                         "smax_p50_cm": float(np.median(smax[m]) * 100) if m.any() else float("nan")})
    with open(a.out / "inventory.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(inv_rows[0].keys()))
        wr.writeheader()
        wr.writerows(inv_rows)

    L += [f"   chk (ED tách theo loại so với ED, phải ~0): trung vị {100 * float(np.median(chks)):.3f}%",
          "   Loại: mat_duong = trên ô đường, tâm -5..+30 cm; duoi_dat = trên ô đường, sâu hơn 5 cm (r8 phạt);",
          "         tren_cao = trên ô đường, cao hơn 30 cm; ngoai_duong = ô không phải đường; ngoai_prior = ô không có prior.",
          "         _hep = trục lớn nhất <= 30 cm, _RONG = > 30 cm. Chỉ hạt tĩnh.",
          "",
          "KHO HẠT (cả model, hạt tĩnh): số hạt | còn đục >0,1 | >0,5 | độ đục TB | rộng >1 m mà đục >0,1 | dz trung vị (cm) | smax trung vị (cm)"]
    for r in inv_rows:
        L.append(f"   {r['loai']:17s} {r['n']:>10,} | {r['n_duc_0.1']:>9,} | {r['n_duc_0.5']:>9,} | {r['op_tb']:6.3f} | "
                 f"{r['n_smax_gt1m_duc']:>7,} | {r['dz_p50_cm']:+7.1f} | {r['smax_p50_cm']:6.1f}")

    # ---- gộp theo camera x dịch x lớp (mọi dải, mọi frame) và riêng hành lang 0-3,4 m
    def agg(sel):
        tot = {"n": 0, "rel": 0.0, "share": np.zeros(NC), "gop": np.zeros(NC), "wdz": np.zeros(NC)}
        for p_ in sel:
            tot["n"] += p_["n"]
            tot["rel"] += p_["rel"]
            for kk in ("share", "gop", "wdz"):
                tot[kk] += p_[kk]
        return tot

    L += ["", "PIXEL ĐƯỜNG: % trọng số | phần góp vào sai số (điểm %) | độ sâu TB so với mặt đất (cm, tâm hạt của loại đó)",
          "   (gộp mọi frame; 'hành lang' = dải 0-3,4 m phía camera nhìn; chỉ in loại có trọng số >= 0,5% hoặc |góp| >= 0,5 điểm)"]
    for cam_name in a.camera:
        for s in a.shifts:
            for scope in ("mọi dải", "hành lang"):
                if scope == "hành lang":
                    if not s:
                        continue
                    bands = {"right_camera": {"phai0-3.4"}, "left_camera": {"trai0-3.4"}}.get(
                        cam_name, {"phai0-3.4", "trai0-3.4"})          # dải 0-3,4 m phía camera nhìn
                else:
                    bands = {b[0] for b in BANDS}
                res = {cls: agg([p_ for (cn, ss, bn, pt, cl), p_ in pools.items()
                                 if cn == cam_name and ss == s and bn in bands and cl == cls]) for cls in ("SAI", "DUNG")}
                ns, nd = res["SAI"]["n"], res["DUNG"]["n"]
                if ns + nd == 0:
                    continue
                L.append(f"\n   {cam_name} dịch {s:+g}, {scope}: SAI {ns:,} px ({100 * ns / (ns + nd):.1f}%), "
                         f"sai số TB {100 * res['SAI']['rel'] / max(ns, 1):+.1f}% | ĐÚNG {nd:,} px")
                L.append(f"      {'loại':17s} | {'SAI: %w':>8s} {'góp':>7s} {'dz cm':>7s} | {'ĐÚNG: %w':>8s} {'góp':>7s} {'dz cm':>7s}")
                for j, cn in enumerate(CATS):
                    vals = []
                    show = False
                    for cls in ("SAI", "DUNG"):
                        t, n = res[cls], max(res[cls]["n"], 1)
                        sh, gp = 100 * t["share"][j] / n, 100 * t["gop"][j] / n
                        dzc = 100 * t["wdz"][j] / max(t["share"][j], 1e-9)
                        show |= res[cls]["n"] > 0 and (sh >= 0.5 or abs(gp) >= 0.5)
                        vals.append(f"{sh:7.1f}% {gp:+6.1f} {dzc:+7.1f}" if res[cls]["n"] else f"{'-':>8s} {'':6s} {'':7s}")
                    if show:
                        L.append(f"      {cn:17s} | {vals[0]} | {vals[1]}")
    txt = "\n".join(L)
    print("\n" + txt, flush=True)
    (a.out / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"Xong: {a.out}")


if __name__ == "__main__":
    main()
