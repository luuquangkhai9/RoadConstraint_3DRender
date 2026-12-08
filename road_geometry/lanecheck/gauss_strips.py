"""Bảng 26 docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md cho model bất kỳ: Gaussian mặt đường theo dải ngang so với quỹ đạo, đọc thẳng từ checkpoint.
Cùng phép tính với docs/phan_tich_03/gaussian_theo_dai.py, chỉ đổi đường dẫn thành tham số.

    python gauss_strips.py --prior road_prior.npz --model r1=<step-000030000.ckpt> --model r13=<...> > out.txt
"""
import argparse
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--prior", required=True, help="road_prior.npz (ô đường dùng chung, cùng file với logs/e3)")
ap.add_argument("--model", action="append", required=True, help="nhãn=đường dẫn step-000030000.ckpt")
a = ap.parse_args()
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

z = np.load(a.prior, allow_pickle=True)
Hm = z["Hm"]
x0, y0, cell = float(z["x0"]), float(z["y0"]), float(z["cell"])
F = z["cam_traj"].reshape(6, 40, 3)[0]


def look(G, x, y, fill=np.nan):
    i = np.floor((y - y0) / cell).astype(int)
    j = np.floor((x - x0) / cell).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < G.shape[0]) & (j < G.shape[1])
    r = np.full(np.shape(x), fill, dtype=np.float32)
    r[ok] = G[i[ok], j[ok]]
    return r


strips = [("lan xe  -1..1", -1, 1), ("ben phai 0..3.4", 0, 3.4), ("ben phai 3.4..7", 3.4, 7), ("ben trai -7..-3.4", -7, -3.4)]
zones = [("giua canh", (-60, 60)), ("dau canh y<-64", (-75, -64))]
kw = {"weights_only": False} if "weights_only" in torch.load.__code__.co_varnames else {}
print("Gaussian tĩnh, độ đục > 0,02. Lớp mặt đường = |dz| <= 0,3 m. G/m2 = mật độ lớp mặt đường; s2/s3 = trục giữa/lớn trung vị;"
      " diện tích do G dài > 20 cm = tỉ lệ diện tích (độ đục x s2 x s3) do Gaussian có trục lớn > 20 cm; dz = độ cao so với mặt đất.")
for spec in a.model:
    m, path = spec.split("=", 1)
    c = torch.load(path, map_location="cpu", **kw)["pipeline"]
    p = lambda k: c["_model.gauss_params." + k].float().numpy()  # noqa: E731
    st = p("id")[:, 0] > 41.5
    mu = p("means")[st]
    o = 1 / (1 + np.exp(-p("opacities")[st, 0]))
    s = np.sort(np.exp(p("scales")[st]), 1)
    keep = o > .02
    mu, o, s = mu[keep], o[keep], s[keep]
    dz = mu[:, 2] - look(Hm, mu[:, 0], mu[:, 1])
    lat = mu[:, 0] - np.interp(mu[:, 1], F[:, 1], F[:, 0])
    for zn, (y1, y2) in zones:
        for sn, l0, l1 in strips:
            q = (mu[:, 1] > y1) & (mu[:, 1] < y2) & (lat >= l0) & (lat < l1)
            ar = (y2 - y1) * (l1 - l0)
            L = q & (abs(dz) <= .3)
            U = q & (dz < -.3) & (dz > -6)
            B = q & (dz < .3) & (dz > -6) & (s[:, 2] > .5)
            if not L.any():
                print(f"{m:5s} {zn:15s} {sn:18s} không có Gaussian lớp mặt đường")
                continue
            d = dz[L] * 100
            w = o[L] * s[L, 1] * s[L, 2]
            big = (w[s[L, 2] > .2]).sum() / w.sum()
            print(f"{m:5s} {zn:15s} {sn:18s} {L.sum() / ar:6.0f} G/m2 s2/s3 tv {np.median(s[L, 1]) * 1000:.0f}/"
                  f"{np.median(s[L, 2]) * 1000:.0f} mm p90 s3 {np.percentile(s[L, 2], 90) * 1000:.0f} mm | dien tich do G dai>20cm "
                  f"{100 * big:4.1f}% | dz p5/50/95 {np.percentile(d, [5, 50, 95]).round(1)} cm | Gaussian to >50cm/100m2 "
                  f"{B.sum() / ar * 100:.1f}, duoi dat >30cm {U.sum() / ar * 100:.0f}/100m2", flush=True)
    del c
