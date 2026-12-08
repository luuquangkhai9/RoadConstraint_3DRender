"""Slide 14: công thức loss độ sâu dạng L1 -> figs_segment_do_cao/16_loss_depth_l1.png"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams["mathtext.fontset"] = "cm"
f = plt.figure(figsize=(8, 1.4))
f.text(0.5, 0.5, r"$\mathcal{L}_{\mathrm{depth}} = \dfrac{1}{|\Omega|}\sum_{p\in\Omega}\left|\,ED(p) - D^{*}(p)\,\right|$",
       ha="center", va="center", fontsize=30)
out = Path(__file__).resolve().parent / "figs_segment_do_cao" / "16_loss_depth_l1.png"
f.savefig(out, dpi=250, transparent=True, bbox_inches="tight", pad_inches=0.05)
print(out)
