"""Đổi màu ảnh độ sâu / sai số đã render (JPG) sang tông cam vàng mà không cần render lại trên server.

Ảnh độ sâu của lanecheck/lane_viz.py tô bằng turbo(sqrt(inv_depth)); ở đây tra ngược turbo (bảng 1024 mức,
lân cận gần nhất trong RGB) để lấy lại x = sqrt(inv_depth) rồi tô lại bằng inferno (gần = vàng sáng, xa = tím đen),
cùng bảng màu với ảnh độ sâu render ở slide 21-22. Pixel đen (không có bề mặt) giữ đen.

Ảnh sai số (trắng -> đỏ = báo xa, trắng -> xanh = báo gần, đậm hẳn ở ±30%) được tra ngược thành t trong [-1, 1]
rồi tô lại: báo xa = kem -> vàng -> cam -> nâu đỏ (YlOrBr), báo gần giữ xanh, nền xám giữ nguyên.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lanecheck"))
from lane_viz import turbo  # noqa: E402

from matplotlib import colormaps  # noqa: E402

N = 1024
_X = np.linspace(0, 1, N)
_TURBO = turbo(_X).astype(np.float32)            # [N, 3]
_INFERNO = colormaps["inferno"](_X)[:, :3].astype(np.float32)
_YLORBR = colormaps["YlOrBr"](_X)[:, :3].astype(np.float32)


def _nearest(lut, px, chunk=1 << 18):
    out = np.empty(len(px), np.int32)
    for i in range(0, len(px), chunk):
        p = px[i:i + chunk]
        d = (p * p).sum(1, keepdims=True) - 2 * p @ lut.T + (lut * lut).sum(1)[None]
        out[i:i + chunk] = d.argmin(1)
    return out


DMAX_TURBO = 80.0     # lane_viz.DEPTH_MAX
D_NEAR, D_FAR = 1.5, 80.0
T0 = 0.42             # bỏ phần tím đen của inferno: gần = đỏ cam, xa = vàng nhạt


def depth_from_turbo(img):
    """uint8 turbo -> độ sâu (m); không có bề mặt -> inf."""
    a = img.astype(np.float32) / 255
    flat = a.reshape(-1, 3)
    x = _X[_nearest(_TURBO, flat)]
    inv = x ** 2 * (1 - 1 / DMAX_TURBO) + 1 / DMAX_TURBO
    d = 1 / inv
    d[flat.max(1) < 0.06] = np.inf                # đen = không có bề mặt (turbo(0) có max ~0.14)
    return d.reshape(a.shape[:2])


def depth_t(d):
    """độ sâu -> vị trí trên inferno (log, gần = T0, xa = 1)."""
    s = np.clip(np.log(np.clip(d, D_NEAR, D_FAR) / D_NEAR) / np.log(D_FAR / D_NEAR), 0, 1)
    return T0 + (1 - T0) * s


def depth_turbo_to_inferno(img):
    """img: uint8 [H, W, 3] ảnh độ sâu turbo -> uint8 cam vàng (inferno 0.42-1, log độ sâu)."""
    t = depth_t(depth_from_turbo(img))
    out = _INFERNO[(t * (N - 1)).astype(int)]
    return (out * 255 + 0.5).astype(np.uint8)


def depth_colorbar(width, height, ticks=(2, 5, 10, 20, 40, 80)):
    """Thanh màu ngang (không chữ) + vị trí x (0-1) của các mốc để đặt nhãn bằng chữ Canva."""
    d = D_NEAR * (D_FAR / D_NEAR) ** np.linspace(0, 1, width)
    row = _INFERNO[(depth_t(d) * (N - 1)).astype(int)]
    bar = np.repeat(row[None], height, 0)
    pos = [float(np.log(t / D_NEAR) / np.log(D_FAR / D_NEAR)) for t in ticks]
    return (bar * 255 + 0.5).astype(np.uint8), pos


def err_to_orange(img):
    """Ảnh sai số trắng-đỏ / trắng-xanh trên nền xám -> kem-vàng-cam cho báo xa, giữ xanh cho báo gần."""
    a = img.astype(np.float32) / 255
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(-1), a.min(-1)
    # nền xám tối (0.35 * độ sáng) : max <= ~0.36 và gần như không bão hoà
    bg = (mx < 0.40) & ((mx - mn) < 0.08)
    # phía đỏ: col = 1 - t*(1-red) => g = b = 1 - 0.95 t ; r = 1 - 0.1 t
    red_side = (r >= b) & ~bg
    t_red = np.clip((1 - (g + b) / 2) / 0.95, 0, 1)
    out = a.copy()
    # thang YlOrBr: t=0 -> kem rất nhạt (0.0), t=0.5 (ngưỡng 15%) -> cam, t=1 -> nâu đỏ
    lut_pos = np.clip(t_red, 0, 1)
    col = _YLORBR[(lut_pos * 0.92 * (N - 1)).astype(int)]
    out[red_side] = col[red_side]
    # tím (không có bề mặt) giữ nguyên: r≈b cao, g thấp
    purple = (np.abs(r - b) < 0.12) & (r > 0.55) & (g < 0.35)
    out[purple] = a[purple]
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
