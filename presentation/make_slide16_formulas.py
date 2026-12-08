"""Slide 16: 2 công thức loss rút gọn -> figs_segment_do_cao/17_loss_flat.png, 18_loss_normal.png"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams["mathtext.fontset"] = "cm"
D = Path(__file__).resolve().parent / "figs_segment_do_cao"
for name, tex in [("17_loss_flat.png", r"$\mathcal{L}_{\mathrm{flat}} = \dfrac{1}{|\mathcal{G}|}\sum_{G\in\mathcal{G}}\max\left(0,\ s_{\min}(G) - 3\,\mathrm{mm}\right)$"),
                  ("18_loss_normal.png", r"$\mathcal{L}_{\mathrm{normal}} = \dfrac{1}{|\mathcal{G}|}\sum_{G\in\mathcal{G}}\left(1 - \left|\,\mathbf{n}_G\cdot\mathbf{n}_{\mathrm{road}}\,\right|\right)$")]:
    f = plt.figure(figsize=(8, 1.4)); f.text(0.5, 0.5, tex, ha="center", va="center", fontsize=30)
    f.savefig(D / name, dpi=250, transparent=True, bbox_inches="tight", pad_inches=0.05); plt.close(f)
    from PIL import Image; print(name, Image.open(D / name).size)
