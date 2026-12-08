"""Công thức (ảnh PNG nền trong) cho phần Phương pháp theo r13.
Cách dùng: python make_method_r13_formulas.py <outdir>
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "cm"
COLOR = "#10074b"
F = {
    "f_extent": r"$\mathcal{L}_{\mathrm{extent}}=\dfrac{1}{|\mathcal{G}^{+}|}\sum_{G\in\mathcal{G}^{+}}\ \sum_{k=1}^{2}\max\left(0,\ \log s_k(G)-\log 10\,\mathrm{cm}\right)$",
    "f_vc": r"$\mathcal{L}_{\mathrm{vc}}=\dfrac{1}{|\Omega_v|}\sum_{p\in\Omega_v}\max\left(0,\ \log ED_v(p)-\log\left(1.05\,D^{*}_v(p)\right)\right)$",
    "f_total": r"$\mathcal{L}=\mathcal{L}_{\mathrm{SplatAD}}+\lambda(t)\left(\mathcal{L}_{\mathrm{depth}}+\mathcal{L}_{\mathrm{vc}}+\mathcal{L}_{\mathrm{flat}}+\mathcal{L}_{\mathrm{normal}}+\mathcal{L}_{\mathrm{extent}}\right)$",
    "f_lambda": r"$\lambda(t)=0.1\cdot\min\left(1,\ \max\left(0,\ \dfrac{t-1000}{1000}\right)\right)$",
}
out = sys.argv[1]
for name, tex in F.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=40, color=COLOR)
    fig.savefig(f"{out}/{name}.png", dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    from PIL import Image
    im = Image.open(f"{out}/{name}.png")
    print(name, im.size)
