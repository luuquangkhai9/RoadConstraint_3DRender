# Biên dịch kernel CUDA của SplatAD (lần đầu ~5-15 phút) + kiểm tra method 'splatad' đã đăng ký
import time, traceback, torch
ok = True

# 1) Kernel camera của SplatAD. Bản gsplat của SplatAD có thêm tham số `velocities` (cho rolling shutter):
#    rasterization(means, quats, scales, opacities, colors, velocities, viewmats, Ks, width, height, ...)
try:
    t = time.time()
    from gsplat.rendering import rasterization, lidar_rasterization  # noqa: F401  (lidar = kernel riêng của SplatAD)
    d = "cuda"
    img, alpha, _ = rasterization(
        torch.tensor([[0., 0., 3.]], device=d), torch.tensor([[1., 0, 0, 0]], device=d),
        torch.tensor([[0.3, 0.1, 0.1]], device=d), torch.tensor([0.9], device=d), torch.tensor([[1., 0, 0]], device=d),
        torch.zeros(1, 3, device=d),
        torch.eye(4, device=d)[None], torch.tensor([[[100., 0, 64], [0, 100., 64], [0, 0, 1]]], device=d), 128, 128)
    torch.cuda.synchronize()
    print(f"[OK] kernel camera: ảnh {tuple(img.shape)}, alpha max {alpha.max().item():.3f}, {time.time()-t:.0f}s")
except Exception:
    ok = False; traceback.print_exc(); print("[LỖI] kernel camera của SplatAD\n")

# 2) Dataparser PandaSet (import cả devkit pandaset + zod, giống lúc train)
try:
    import zod, pandaset  # noqa: F401
    from nerfstudio.data.dataparsers import pandaset_dataparser  # noqa: F401
    print("[OK] import pandaset + zod + pandaset_dataparser")
except Exception as e:
    ok = False; traceback.print_exc(); print("[LỖI] import dataparser PandaSet\n")

# 3) Method 'splatad' đã đăng ký
try:
    from nerfstudio.configs.method_configs import method_configs
    has = "splatad" in method_configs
    ok &= has
    print("[OK]" if has else "[LỖI]", "method 'splatad' có trong neurad-studio:", has)
except Exception as e:
    ok = False; traceback.print_exc(); print("[LỖI] nạp method_configs")
    if "tinycudann" in repr(e) or "tcnn" in repr(e):
        print("-> Cần tiny-cuda-nn: cài tiny-cuda-nn (setup_env.sh chưa cài; báo lại để thêm).")

print("\n==> TẤT CẢ OK, train được" if ok else "\n==> CÓ LỖI ở trên -> sửa trước khi train")
raise SystemExit(0 if ok else 1)
