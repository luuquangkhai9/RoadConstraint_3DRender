"""Bước C (phần 1): nạp model SplatAD đã train, render toàn bộ frame eval + ảnh dịch làn ra đĩa.

Chạy BẰNG PYTHON CỦA MÔI TRƯỜNG neurad-studio:
    python render_eval.py --load-config outputs/.../config.yml --out /kaggle/working/splatad_eval/001

Kết quả (do pipeline eval của neurad-studio ghi khi dump_img_to_disk=True):
    <out>/fid/gt_rgb/*.png, <out>/fid/pred_rgb/*.png        ảnh thật và ảnh render (frame eval)
    <out>/fid/lane_shift_{2,3}/*.png, vertical_shift_1, actor_shift_*   (khi tính FID)
    <out>/metrics.json                                       PSNR/SSIM/LPIPS/FID... trung bình

Mặc định BỎ eval lidar: việc lọc scene chỉ cần ảnh camera, còn eval lidar (chamfer distance trên GPU)
dễ hết VRAM trên T4. Thêm --with-lidar nếu cần chỉ số lidar.
"""
import argparse
import gc
import json
import os
from pathlib import Path

# Giảm phân mảnh bộ nhớ GPU (phải đặt trước khi import torch)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")


def to_jsonable(v):
    try:
        return float(v)
    except Exception:
        return str(v)


def write_frame_index(pipeline, fid_dir):
    """Ghi fid/frames.json: ảnh <idx>.png thuộc camera nào, chụp lúc nào.

    Pipeline neurad-studio đặt tên ảnh eval theo camera.metadata["cam_idx"] = chỉ số trong eval dataset,
    nên tra được đường dẫn ảnh gốc (.../camera/<tên camera>/NN.jpg) -> tên camera + số frame.
    Dùng để làm video từng camera thay vì trộn lẫn 6 camera.
    """
    try:
        ds = pipeline.datamanager.eval_dataset
        files = ds._dataparser_outputs.image_filenames
        times = getattr(ds.cameras, "times", None)
        frames = []
        for i, fn in enumerate(files):
            p = Path(fn)
            t = float(times[i].item()) if times is not None else None
            frames.append({"idx": i, "camera": p.parent.name, "frame": p.stem, "time": t})
        fid_dir.mkdir(parents=True, exist_ok=True)
        (fid_dir / "frames.json").write_text(json.dumps(frames, indent=1))
        cams = sorted({f["camera"] for f in frames})
        print(f"Đã ghi {fid_dir / 'frames.json'}: {len(frames)} ảnh eval, camera {cams}")
    except Exception as e:
        print("CẢNH BÁO: không ghi được frames.json (video sẽ trộn các camera):", repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data-root", type=Path, default=None, help="Đổi đường dẫn dữ liệu nếu đã di chuyển")
    ap.add_argument("--no-fid", action="store_true", help="Bỏ tính FID và ảnh dịch làn (nhanh hơn)")
    ap.add_argument("--with-lidar", action="store_true", help="Chạy cả eval lidar (tốn VRAM)")
    a = ap.parse_args()

    import torch
    import yaml
    from nerfstudio.utils.eval_utils import eval_setup

    # eval_setup tìm checkpoint ở output_dir/experiment/method/timestamp/nerfstudio_models (đường dẫn lúc train).
    # Model có thể đã được chuyển chỗ (vd. output phiên Kaggle trước, nằm trong /kaggle/input)
    # -> sửa các trường đó theo vị trí thật của config.yml, ghi ra file config tạm.
    cfg = yaml.load(a.load_config.read_text(), Loader=yaml.Loader)
    run_dir = a.load_config.resolve().parent          # .../<output_dir>/<experiment>/<method>/<timestamp>
    cfg.output_dir = run_dir.parents[2]
    cfg.experiment_name = run_dir.parents[1].name
    cfg.method_name = run_dir.parents[0].name
    cfg.timestamp = run_dir.name
    if a.data_root is not None:
        cfg.pipeline.datamanager.dataparser.data = a.data_root
    patched = Path(f"/tmp/_render_eval_config_{os.getpid()}.yml")   # theo PID: chạy song song không ghi đè nhau
    patched.write_text(yaml.dump(cfg), "utf8")

    config, pipeline, ckpt, step = eval_setup(patched)
    print(f"Đã nạp checkpoint {ckpt} (step {step})")

    if not a.with_lidar:
        # fixed_indices_eval_lidar_dataloader là property của lớp datamanager -> thay ở cấp lớp bằng danh sách rỗng
        try:
            setattr(type(pipeline.datamanager), "fixed_indices_eval_lidar_dataloader", property(lambda self: []))
            assert len(pipeline.datamanager.fixed_indices_eval_lidar_dataloader) == 0
            print("Bỏ eval lidar (thêm --with-lidar nếu cần)")
        except Exception as e:
            print("CẢNH BÁO: không tắt được eval lidar:", repr(e))
    model = pipeline.model
    if hasattr(model, "chamfer_distance"):
        # Chamfer distance của lidar: lấy mẫu tối đa 30k điểm, hết VRAM thì trả NaN thay vì dừng cả chương trình
        orig_cd = model.chamfer_distance

        def safe_cd(pred, gt, n=30000):
            def sub(x):
                if x.ndim >= 2 and x.shape[-2] > n:
                    x = x[..., torch.randperm(x.shape[-2], device=x.device)[:n], :]
                return x
            try:
                return orig_cd(sub(pred), sub(gt))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                return torch.tensor(float("nan"))
        model.chamfer_distance = safe_cd

    # FID chỉ là chỉ số phụ. Có FID (vd. dịch làn) báo "More than one sample is required..." (lệch phiên bản
    # torchmetrics với neurad-studio) -> trả NaN cho FID đó thay vì hỏng cả lần eval rồi phải render lại từ đầu.
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        _orig_fid_compute = FrechetInceptionDistance.compute

        def _safe_fid_compute(self):
            try:
                return _orig_fid_compute(self)
            except RuntimeError as e:
                print("  (FID bỏ qua:", str(e)[:80], ")")
                return torch.tensor(float("nan"))
        FrechetInceptionDistance.compute = _safe_fid_compute
    except Exception as e:
        print("CẢNH BÁO: không vá được FID:", repr(e))

    a.out.mkdir(parents=True, exist_ok=True)
    write_frame_index(pipeline, a.out / "fid")

    @torch.no_grad()   # pipeline gốc chạy eval lidar khi vẫn bật gradient -> giữ đồ thị autograd (tốn VRAM) và lỗi .numpy()
    def run_eval(eval_step):
        try:
            return pipeline.get_average_eval_image_metrics(
                step=eval_step, output_path=a.out, get_std=True, dump_img_to_disk=True)
        except TypeError as e:
            if "dump_img_to_disk" not in str(e):
                raise
            return pipeline.get_average_eval_image_metrics(step=eval_step, output_path=a.out, get_std=True)

    # step=None -> pipeline của neurad-studio tính thêm FID + render dịch làn / dịch actor.
    # step=<số> không thuộc calc_fid_steps -> chỉ render frame eval (không FID, không dịch làn).
    metrics = None
    if a.no_fid:
        metrics = run_eval(step)
    else:
        failed = False
        try:
            metrics = run_eval(None)
        except Exception:
            import traceback
            traceback.print_exc()
            failed = True
        if failed:
            # Thử lại NGOÀI khối except: traceback đã được giải phóng -> bộ nhớ GPU của lần trước được thu hồi
            gc.collect()
            torch.cuda.empty_cache()
            print("\nLỖI khi render kèm FID / dịch làn -> chạy lại chỉ với frame eval "
                  "(ảnh dịch làn đã ghi trước khi lỗi vẫn được giữ)", flush=True)
            metrics = run_eval(step)

    out = {"config": str(a.load_config), "checkpoint": str(ckpt), "step": step,
           "metrics": {k: to_jsonable(v) for k, v in metrics.items()}}
    (a.out / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["metrics"], indent=2))
    n_gt = len(list((a.out / "fid" / "gt_rgb").glob("*.png")))
    n_pred = len(list((a.out / "fid" / "pred_rgb").glob("*.png")))
    print(f"\nĐã ghi {n_gt} ảnh GT, {n_pred} ảnh render vào {a.out / 'fid'}")
    if n_gt == 0 or n_pred == 0:
        raise SystemExit("LỖI: không có ảnh eval nào được ghi ra đĩa")


if __name__ == "__main__":
    main()
