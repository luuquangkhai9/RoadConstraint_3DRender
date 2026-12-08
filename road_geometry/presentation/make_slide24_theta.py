"""Slide 24 (gộp 25): công thức lệch pháp tuyến -> figs_segment_do_cao/19_metric_theta.png"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
plt.rcParams["mathtext.fontset"] = "cm"
D = Path(__file__).resolve().parent / "figs_segment_do_cao"
tex = r"$\theta(p) = \arccos\left|\,\mathbf{n}(p)^{\top}\mathbf{n}_{\mathrm{road}}(p)\,\right|,\qquad \mathbf{n}(p) = \dfrac{\sum_i w_i\,\mathbf{n}_i}{\left\|\sum_i w_i\,\mathbf{n}_i\right\|}$"
f = plt.figure(figsize=(9, 1.4)); f.text(0.5, 0.5, tex, ha="center", va="center", fontsize=30)
f.savefig(D / "19_metric_theta.png", dpi=250, transparent=True, bbox_inches="tight", pad_inches=0.05); plt.close(f)
print(Image.open(D / "19_metric_theta.png").size)
