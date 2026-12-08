"""Mặt đường có KÍN và PHẲNG không khi nhìn từ vị trí CHƯA THẤY lúc train (dịch làn 0/1/2/3 m).

Chỉ số loss độ sâu / PSNR ở góc train không phân biệt được "đúng độ sâu nhưng lởm chởm" với "phẳng thật". Script này
render hình học (không giải mã ảnh) của Gaussian TĨNH (bỏ xe, người: chúng che mặt đường) ở camera dịch ngang, rồi so bề
mặt render được với mặt đất thật (bản đồ độ cao dựng từ lidar EVAL, độc lập với dữ liệu train).

Pixel được tính: tia camera cắt mặt đất thật ở ô đường (ô đường E3, dùng chung cho mọi model) với D* trong [dmin, dmax].
Chỉ số (mỗi camera x độ dịch x khoảng cách):
    hole        tỉ lệ pixel đường có độ đục tích luỹ < 0.95 (thủng: nhìn xuyên mặt đường)            -> KÍN
    dz_p50/p90  |độ cao điểm render − mặt đất thật| (cm), điểm render = gốc camera + ED · tia              -> PHẲNG, đúng chỗ
    rough       |chênh dz giữa 2 pixel kề nhau| trung vị (cm): lồi lõm tần số cao                       -> KHÔNG LỒI LÕM
    nerr_p50/90 góc giữa pháp tuyến render (trộn theo độ đục, trục ngắn nhất của Gaussian) và pháp tuyến mặt đất (°)
    bad15       tỉ lệ pixel |ED − D*| / D* > 15%

--median: đo lại dz, rough, bad15 với độ sâu TRUNG VỊ (nơi độ đục tích luỹ của tia chạm 0.5, cách SplatAD đọc range
lidar khi suy luận) thay cho ED. hole, nerr không phụ thuộc cách đọc độ sâu nên không đo lại. Kết quả ở flat.json
("all_median", "cameras_median"); bảng thêm mục "ED và trung vị".

1) render (môi trường neurad-studio, GPU):
    python road_flatness.py render --load-config <config.yml> --label e2 --prior <logs/e3/road_prior.npz> --out <diag/e2/flat>
   Ra: flat.json, preview_<camera>.png (hàng = độ dịch; cột = ảnh render | dz | lệch pháp tuyến), per_frame.csv
2) table (numpy):
    python road_flatness.py table --run base=<diag/base/flat> --run e2=<...> --out <compare/flatness.md>
"""
import argparse
import csv
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BINS = {"1-10m": (1.0, 10.0), "10-30m": (10.0, 30.0), "1-30m": (1.0, 30.0)}
METRICS = [("hole", "Thủng: pixel đường có độ đục < 0.95 (%)", 100, ".1f"),
           ("dz_p50", "Độ cao bề mặt render lệch mặt đất thật, trung vị (cm)", 1, ".1f"),
           ("dz_p90", "Độ cao bề mặt render lệch mặt đất thật, p90 (cm)", 1, ".1f"),
           ("rough", "Lồi lõm: chênh độ cao giữa 2 pixel kề nhau, trung vị (cm)", 1, ".2f"),
           ("nerr_p50", "Lệch pháp tuyến bề mặt render, trung vị (°)", 1, ".1f"),
           ("nerr_p90", "Lệch pháp tuyến bề mặt render, p90 (°)", 1, ".1f"),
           ("bad15", "Độ sâu sai > 15% (%)", 100, ".1f")]
MED_KEYS = ("bad15", "dz_p50", "dz_p90", "rough")      # chỉ số phụ thuộc cách đọc độ sâu -> đo lại với trung vị


def median_depth(probe, cam, keep):
    """Độ sâu trung vị của tia camera (chỉ Gaussian có keep = 1): đường cong độ đục W(Z) như render_depth.OpacityProbe
    (kênh [z_i < Z_k], z_i = độ sâu tâm theo trục nhìn, cùng đại lượng ED dùng), rồi lấy Z tại W = 0.5 (NaN nếu không chạm)."""
    import torch
    from ground_probe import Probe
    from render_depth import OPACITY_Z, median_from_curve
    z = torch.tensor(OPACITY_Z, dtype=torch.float32, device=probe.model.device)
    orig, box = probe.orig, {}

    def hooked(*args, **kw):
        if args or "means" not in kw:
            return orig(*args, **kw)
        vm = kw["viewmats"].reshape(-1, 4, 4)[0]
        zc = kw["means"] @ vm[2, :3] + vm[2, 3]
        kw2 = dict(kw, colors=(zc[:, None] < z[None]).float(), render_mode="RGB")
        if keep is not None:
            kw2["opacities"] = kw["opacities"] * keep
        render, _, _ = orig(**kw2)
        box["W"] = render[0]
        raise Probe._Done()

    probe._run(cam, hooked)
    return median_from_curve(box["W"], z)


# ---------------------------------------------------------------------------
def frame_values(ed, acc, n_w, dstar, d, o, hm, road_map, nmaps, dmin, dmax):
    """Mọi tensor torch cùng thiết bị. ed, acc, dstar [h,w]; n_w [h,w,3] pháp tuyến render (world); d [h,w,3] hướng tia
    world ứng với 1 m độ sâu; o [3] gốc camera. hm / road_map / nmaps: HeightMap (độ cao, ô đường 0/1, pháp tuyến x/y/z).
    Trả dict mảng numpy cho các pixel đường (đã lọc), kèm 'rough' (theo cặp pixel kề)."""
    import torch
    g = o + torch.nan_to_num(dstar)[..., None] * d                       # điểm mặt đất thật trên tia
    road = torch.isfinite(dstar) & (dstar >= dmin) & (dstar <= dmax)
    road &= torch.nan_to_num(road_map(g[..., 0], g[..., 1])) > 0.5
    surf = road & torch.isfinite(ed) & (acc >= 0.5)                       # có bề mặt để đo độ cao / pháp tuyến
    p = o + torch.nan_to_num(ed)[..., None] * d                           # điểm bề mặt render
    dz = p[..., 2] - hm(p[..., 0], p[..., 1])
    surf &= torch.isfinite(dz)                                            # điểm render rơi ngoài bản đồ: không đo được
    dz = torch.where(surf, dz, torch.full_like(dz, float("nan")))
    nt = torch.stack([m(g[..., 0], g[..., 1]) for m in nmaps], -1)
    nt = nt / nt.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    nn_ = n_w.norm(dim=-1)
    cosv = ((n_w / nn_[..., None].clamp_min(1e-8)) * nt).sum(-1).abs().clamp(0, 1)
    nerr = torch.rad2deg(torch.acos(cosv))
    nok = surf & (nn_ > 0.5) & torch.isfinite(nerr)       # pháp tuyến trộn (đã chia độ đục) đủ nhất quán, không triệt nhau
    # lồi lõm: chênh dz giữa 2 pixel kề nhau (ngang + dọc), cả hai đều đo được
    rough = torch.cat([(dz[:, 1:] - dz[:, :-1]).abs().reshape(-1), (dz[1:] - dz[:-1]).abs().reshape(-1)])
    dpair = torch.cat([dstar[:, 1:].reshape(-1), dstar[1:].reshape(-1)])
    okr = torch.isfinite(rough)
    rel = (ed - dstar).abs() / dstar.clamp_min(1e-3)
    bad = torch.where(torch.isfinite(ed) & (acc >= 0.5), rel > 0.15, torch.ones_like(road))   # không có bề mặt = sai
    cpu = lambda x: x.float().cpu().numpy()  # noqa: E731
    return {"dstar": cpu(dstar[road]), "hole": cpu((acc < 0.95)[road]), "bad15": cpu(bad[road]),
            "dz_dstar": cpu(dstar[surf]), "dz": cpu(dz[surf].abs() * 100),
            "n_dstar": cpu(dstar[nok]), "nerr": cpu(nerr[nok]),
            "r_dstar": cpu(dpair[okr]), "rough": cpu(rough[okr] * 100)}


def summarize(V):
    """V: dict các mảng đã nối qua nhiều frame -> {bin: chỉ số}."""
    out = {}
    for b, (lo, hi) in BINS.items():
        def sel(key, dkey):
            x, dd = V[key], V[dkey]
            return x[(dd >= lo) & (dd < hi)] if len(x) else x
        hole, bad, dz, ne, ro = sel("hole", "dstar"), sel("bad15", "dstar"), sel("dz", "dz_dstar"), \
            sel("nerr", "n_dstar"), sel("rough", "r_dstar")
        pc = lambda x, q: float(np.percentile(x, q)) if len(x) else float("nan")  # noqa: E731
        out[b] = {"n_px": int(len(hole)), "hole": float(hole.mean()) if len(hole) else float("nan"),
                  "bad15": float(bad.mean()) if len(bad) else float("nan"),
                  "dz_p50": pc(dz, 50), "dz_p90": pc(dz, 90), "rough": pc(ro, 50),
                  "nerr_p50": pc(ne, 50), "nerr_p90": pc(ne, 90)}
    return out


def subsample(v, n, rng):
    """Giữ tối đa n phần tử mỗi nhóm mảng (cùng chỉ số trong nhóm) để gom nhiều frame không tốn bộ nhớ."""
    out = {}
    for keys in (("dstar", "hole", "bad15"), ("dz_dstar", "dz"), ("n_dstar", "nerr"), ("r_dstar", "rough")):
        m = len(v[keys[0]])
        idx = rng.choice(m, n, replace=False) if m > n else slice(None)
        for k in keys:
            out[k] = v[k][idx]
    return out


# ---------------------------------------------------------------------------
def cmd_render(a):
    import torch
    from ground_probe import HeightMap, Probe, build_ground_map, ground_depth, pixel_rays, scan_points
    from render_depth import camera_frames, load_pipeline
    from splatad_e2 import load_road_prior, normal_grid

    pipeline = load_pipeline(a.load_config, a.data_root)
    model, dm = pipeline.model, pipeline.datamanager
    model.eval()
    dev = model.device
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    rp = load_road_prior(a.prior, dev)

    # mặt đất thật: bản đồ độ cao từ lidar EVAL (như ground_probe --map-split eval), pháp tuyến từ độ dốc của nó
    train_scans, eval_scans = scan_points(dm.train_lidar_dataset), scan_points(dm.eval_lidar_dataset)
    traj = np.stack([s[2] for s in sorted(train_scans + eval_scans, key=lambda s: s[0])])
    cam_xy = [ds_.cameras.camera_to_worlds[:, :2, 3].numpy() for ds_ in (dm.train_dataset, dm.eval_dataset)]
    Hm, x0, y0, _ = build_ground_map(np.concatenate([s[1] for s in eval_scans]), np.concatenate([traj[:, :2]] + cam_xy),
                                     cell=0.5)
    hm = HeightMap(Hm, x0, y0, 0.5, dev)
    nrm = normal_grid(Hm, 0.5)
    nmaps = [HeightMap(nrm[k], x0, y0, 0.5, dev) for k in range(3)]
    road_map = rp.road_map

    ids = model.gauss_params["id"].detach().reshape(-1)
    keep = (ids > int(model.dynamic_actors.n_actors) - 0.5).float()        # chỉ Gaussian tĩnh
    probe = Probe(model)
    shift_sign = dm.eval_lidar_dataset.metadata.get("lane_shift_sign", 1)
    rng = np.random.default_rng(0)
    rng_m = np.random.default_rng(1)
    res, rows = {"label": a.label, "shifts": a.shifts, "cameras": {}, "dmin": a.dmin, "dmax": a.dmax}, []
    pooled = {s: [] for s in a.shifts}
    pooled_m = {s: [] for s in a.shifts}
    if a.median:
        res["cameras_median"] = {}
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import cm
    from PIL import Image

    for cam_name in a.camera:
        frames = [f for f in camera_frames(dm, cam_name) if a.split in ("all", f["split"])][::a.frame_step]
        if a.max_frames:
            frames = frames[:a.max_frames]
        if not frames:
            print(f"BỎ QUA {cam_name}: không có frame")
            continue
        acc_v = {s: [] for s in a.shifts}
        acc_m = {s: [] for s in a.shifts}
        kprev = len(frames) // 2
        prev_rows = []
        t0 = time.time()
        print(f"\n=== [{a.label}] {cam_name}: {len(frames)} frame x dịch {a.shifts} m", flush=True)
        for k, f in enumerate(frames):
            dset, i = f["_ds"], f["idx"]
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
                    H, W = G["acc"].shape
                    scale = W / float(c.width.item())
                    K = torch.tensor([[float(c.fx) * scale, 0, float(c.cx) * scale],
                                      [0, float(c.fy) * scale, float(c.cy) * scale], [0, 0, 1]], device=dev)
                    c2w = probe.dstar_c2w(c, a.dstar_pose, G["vm"])
                    rays = pixel_rays(K, H, W, a.ds, dev)
                    dstar = ground_depth(hm, c2w, rays)
                    R_cv = c2w[:3, :3] * torch.tensor([1.0, -1.0, -1.0], device=dev)       # OpenGL -> OpenCV
                    sl = (slice(None, None, a.ds), slice(None, None, a.ds))
                    n_w = G["n_cam"][sl] @ R_cv.T
                    d = torch.stack([rays[..., 0], -rays[..., 1], -rays[..., 2]], -1) @ c2w[:3, :3].T
                    v = frame_values(G["ed"][sl], G["acc"][sl], n_w, dstar, d, c2w[:3, 3], hm, road_map, nmaps,
                                     a.dmin, a.dmax)
                    vm_ = None
                    if a.median:
                        med = median_depth(probe, c, keep)[sl]
                        vm_ = frame_values(med, G["acc"][sl], n_w, dstar, d, c2w[:3, 3], hm, road_map, nmaps,
                                           a.dmin, a.dmax)
                        del med
                sm = summarize(v)["1-30m"]
                row = {"camera": cam_name, "k": k, "split": f["split"], "shift_m": s, **sm}
                if vm_ is not None:
                    smm = summarize(vm_)["1-30m"]
                    row.update({f"{kk}_med": smm[kk] for kk in MED_KEYS})
                    acc_m[s].append(subsample(vm_, a.px_per_frame, rng_m))   # rng riêng: phần ED giữ nguyên như lần đo cũ
                rows.append(row)
                acc_v[s].append(subsample(v, a.px_per_frame, rng))
                if k == kprev:          # ảnh xem trước: render đủ (có xe) + bản đồ dz / lệch pháp tuyến
                    with torch.no_grad():
                        rgb = model.get_outputs_for_camera(deepcopy(c))["rgb"][sl].clamp(0, 1).cpu().numpy()
                        p = c2w[:3, 3] + torch.nan_to_num(G["ed"][sl])[..., None] * d
                        dz = (p[..., 2] - hm(p[..., 0], p[..., 1])).cpu().numpy() * 100
                        g = c2w[:3, 3] + torch.nan_to_num(dstar)[..., None] * d
                        road = (torch.isfinite(dstar) & (dstar >= a.dmin) & (dstar <= a.dmax)
                                & (torch.nan_to_num(road_map(g[..., 0], g[..., 1])) > 0.5)).cpu().numpy()
                        nt = torch.stack([m(g[..., 0], g[..., 1]) for m in nmaps], -1)
                        nt = nt / nt.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        ne = torch.rad2deg(torch.acos(((n_w / n_w.norm(dim=-1, keepdim=True).clamp_min(1e-8)) * nt)
                                                      .sum(-1).abs().clamp(0, 1))).cpu().numpy()
                    hole = (G["acc"][sl] < 0.95).cpu().numpy()
                    t_dz = cm.RdBu_r(np.clip((dz + a.dz_range) / (2 * a.dz_range), 0, 1))[..., :3]
                    t_ne = cm.magma(np.clip(np.nan_to_num(ne) / a.nerr_range, 0, 1))[..., :3]
                    base = rgb[:t_dz.shape[0], :t_dz.shape[1]] * 0.35
                    a_dz = np.where(road[..., None], t_dz, base)
                    a_dz[road & hole] = (0, 1, 0)                          # xanh lá = thủng
                    a_ne = np.where(road[..., None], t_ne, base)
                    prev_rows.append(np.concatenate([rgb[:a_dz.shape[0], :a_dz.shape[1]], a_dz, a_ne], 1))
                del G
            if k % 10 == 0 or k == len(frames) - 1:
                print(f"  {k + 1}/{len(frames)} frame, {time.time() - t0:.0f}s", flush=True)
        res["cameras"][cam_name] = {}
        for s in a.shifts:
            V = {kk: np.concatenate([x[kk] for x in acc_v[s]]) for kk in acc_v[s][0]}
            res["cameras"][cam_name][str(s)] = summarize(V)
            pooled[s].append(V)
            r = res["cameras"][cam_name][str(s)]["1-30m"]
            print(f"  dịch {s} m: thủng {100 * r['hole']:.1f}%, |dz| p50 {r['dz_p50']:.1f} cm p90 {r['dz_p90']:.1f} cm, "
                  f"lồi lõm {r['rough']:.2f} cm, lệch pháp tuyến p50 {r['nerr_p50']:.1f}°, sai >15% {100 * r['bad15']:.1f}%",
                  flush=True)
            if acc_m[s]:
                Vm = {kk: np.concatenate([x[kk] for x in acc_m[s]]) for kk in acc_m[s][0]}
                res["cameras_median"].setdefault(cam_name, {})[str(s)] = summarize(Vm)
                pooled_m[s].append(Vm)
                rm = res["cameras_median"][cam_name][str(s)]["1-30m"]
                print(f"           trung vị: |dz| p50 {rm['dz_p50']:.1f} cm p90 {rm['dz_p90']:.1f} cm, "
                      f"lồi lõm {rm['rough']:.2f} cm, sai >15% {100 * rm['bad15']:.1f}%", flush=True)
        if prev_rows:
            img = (np.concatenate(prev_rows, 0) * 255).clip(0, 255).astype(np.uint8)
            Image.fromarray(img).save(out / f"preview_{cam_name}.png")
    res["all"] = {str(s): summarize({kk: np.concatenate([x[kk] for x in pooled[s]]) for kk in pooled[s][0]})
                  for s in a.shifts if pooled[s]}
    if a.median:
        res["all_median"] = {str(s): summarize({kk: np.concatenate([x[kk] for x in pooled_m[s]]) for kk in pooled_m[s][0]})
                             for s in a.shifts if pooled_m[s]}
    res["preview"] = (f"Hàng = dịch {a.shifts} m (frame giữa). Cột: ảnh render | dz = độ cao bề mặt render − mặt đất thật "
                      f"(xanh dương = thấp hơn, đỏ = cao hơn, ±{a.dz_range:g} cm; xanh lá = thủng) | lệch pháp tuyến "
                      f"(0–{a.nerr_range:g}°). Chỉ tô pixel đường.")
    (out / "flat.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(out / "per_frame.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Xong: {out / 'flat.json'}")


# ---------------------------------------------------------------------------
def fmt(x, f, s=1):
    return "—" if x is None or not np.isfinite(x) else format(x * s, f)


def cmd_table(a):
    R = {}
    for spec in a.run:
        name, p = spec.split("=", 1)
        fj = Path(p) / "flat.json"
        if fj.exists():
            R[name] = json.loads(fj.read_text(encoding="utf-8"))
        else:
            print(f"[bỏ qua] {name}: thiếu {fj}")
    assert R, "Không có flat.json nào"
    names = list(R)
    shifts = R[names[0]]["shifts"]
    cams = list(R[names[0]]["cameras"])
    S = ["# Mặt đường khi dịch làn: kín và phẳng?", "",
         f"Frame eval, camera {', '.join(cams)}, chỉ Gaussian tĩnh (bỏ xe/người). Pixel đường: tia camera cắt mặt đất thật "
         f"(lidar **eval**) ở ô đường E3, D\\* trong {R[names[0]]['dmin']:g}–{R[names[0]]['dmax']:g} m. Dịch 0 m = vị trí "
         "camera thật (frame eval, model chưa thấy); dịch 1–3 m = sang làn bên, càng xa càng khó.", "",
         "Model: " + ", ".join(f"`{n}`" for n in names), ""]
    for b in a.bins:
        S += [f"## Khoảng cách {b}", ""]
        S += ["| chỉ số | dịch (m) | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for key, desc, sc, f in METRICS:
            for s in shifts:
                vals = [R[n]["all"].get(str(s), {}).get(b, {}).get(key) for n in names]
                fin = [v for v in vals if v is not None and np.isfinite(v)]
                best = min(fin) if fin else None
                cells = [("**" + fmt(v, f, sc) + "**") if (v is not None and best is not None and v == best and
                                                          len(fin) > 1) else fmt(v, f, sc) for v in vals]
                S.append(f"| {desc} | {s:g} | " + " | ".join(cells) + " |")
        S.append("")
    S += ["## Theo camera (1–30 m, dịch lớn nhất)", "",
          "| camera | chỉ số | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    smax = str(max(shifts))
    for c in cams:
        for key, desc, sc, f in METRICS:
            vals = [R[n]["cameras"].get(c, {}).get(smax, {}).get("1-30m", {}).get(key) for n in names]
            S.append(f"| {c} | {desc} | " + " | ".join(fmt(v, f, sc) for v in vals) + " |")
    S += ["", "**In đậm** = tốt nhất (thấp nhất). Ảnh minh hoạ: `diag/<model>/flat/preview_<camera>.png` — "
          + R[names[0]].get("preview", "")]
    mnames = [n for n in names if "all_median" in R[n]]
    if mnames:
        cols = [f"{n} {lab}" for n in mnames for lab in ("ED", "trung vị")]
        S += ["", "## ED và độ sâu trung vị", "",
              "Cùng pixel, cùng Gaussian; chỉ khác cách đọc độ sâu của tia camera. ED = Σwᵢzᵢ/Σwᵢ (mọi bảng ở trên). "
              "Trung vị = độ sâu tại đó độ đục tích luỹ chạm 0,5 (cách SplatAD đọc range lidar khi suy luận); tia không "
              "chạm 0,5 tính là sai. Thủng và lệch pháp tuyến không phụ thuộc cách đọc nên không lặp lại.", ""]
        for b in a.bins:
            S += [f"### Khoảng cách {b}", "", "| chỉ số | dịch (m) | " + " | ".join(cols) + " |",
                  "|---|---|" + "---|" * len(cols)]
            for key, desc, sc, f in METRICS:
                if key not in MED_KEYS:
                    continue
                for s in shifts:
                    cells = []
                    for n in mnames:
                        cells.append(fmt(R[n]["all"].get(str(s), {}).get(b, {}).get(key), f, sc))
                        cells.append(fmt(R[n]["all_median"].get(str(s), {}).get(b, {}).get(key), f, sc))
                    S.append(f"| {desc} | {s:g} | " + " | ".join(cells) + " |")
            S.append("")
        S += ["### Theo camera: độ sâu sai > 15% (%), 1–10 m, dịch 0 m", "",
              "| camera | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for c in cams:
            cells = []
            for n in mnames:
                cells.append(fmt(R[n]["cameras"].get(c, {}).get("0", {}).get("1-10m", {}).get("bad15"), ".1f", 100))
                cells.append(fmt(R[n].get("cameras_median", {}).get(c, {}).get("0", {}).get("1-10m", {}).get("bad15"),
                                 ".1f", 100))
            S.append(f"| {c} | " + " | ".join(cells) + " |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(S) + "\n", encoding="utf-8")
    print("\n".join(S))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--load-config", required=True, type=Path)
    r.add_argument("--label", required=True)
    r.add_argument("--prior", required=True, type=Path, help="road_prior.npz của E3 (ô đường dùng chung cho mọi model)")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--camera", nargs="+", default=["front_camera", "left_camera", "right_camera"])
    r.add_argument("--split", choices=["all", "train", "eval"], default="eval")
    r.add_argument("--shifts", type=float, nargs="+", default=[0, 1, 2, 3])
    r.add_argument("--ds", type=int, default=2)
    r.add_argument("--dmin", type=float, default=1.0)
    r.add_argument("--dmax", type=float, default=30.0)
    r.add_argument("--max-frames", type=int, default=0)
    r.add_argument("--dstar-pose", choices=["viewmat", "c2w"], default="viewmat",
                    help="Pose tính D*: viewmat gsplat đã render (mặc định) / c2w dataset (cách đo trước 12/2026)")
    r.add_argument("--frame-step", type=int, default=1)
    r.add_argument("--px-per-frame", type=int, default=20000, help="Số pixel giữ lại mỗi frame để gộp phân vị")
    r.add_argument("--dz-range", type=float, default=20.0, help="Thang màu dz (cm)")
    r.add_argument("--nerr-range", type=float, default=30.0, help="Thang màu lệch pháp tuyến (°)")
    r.add_argument("--data-root", type=Path, default=None)
    r.add_argument("--median", action="store_true", help="Đo thêm dz/rough/bad15 với độ sâu trung vị (thêm 1 lần render/ảnh)")
    t = sub.add_parser("table")
    t.add_argument("--run", action="append", required=True, help="tên=thư mục chứa flat.json")
    t.add_argument("--bins", nargs="+", default=["1-30m", "1-10m"], choices=list(BINS))
    t.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    cmd_render(a) if a.cmd == "render" else cmd_table(a)


if __name__ == "__main__":
    main()
