# Kiến trúc 3D Gaussian Splatting (3DGS) và SplatAD

Tài liệu này phục vụ deliverable 1 và 2: phác thảo kiến trúc, nêu rõ **input / output của từng khối** trong pipeline.
Sơ đồ viết bằng Mermaid (xem được trong VS Code với extension *Markdown Preview Mermaid Support*, hoặc trên GitHub).

Nguồn chính:
- 3DGS: Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023.
- SplatAD: Hess et al., *SplatAD: Real-Time Lidar and Camera Rendering with 3D Gaussian Splatting for Autonomous Driving*, CVPR 2025 ([arXiv 2411.16816](https://arxiv.org/abs/2411.16816)).
- Code: [gsplat](https://github.com/nerfstudio-project/gsplat), [nerfstudio splatfacto](https://docs.nerf.studio/nerfology/methods/splat.html), [neurad-studio](https://github.com/georghess/neurad-studio) (chứa SplatAD), [carlinds/splatad](https://github.com/carlinds/splatad) (fork gsplat có kernel lidar).

---

## 1. Bài toán chung

**Novel view synthesis**: cho một tập ảnh (và với lái xe tự động: cả lidar) của một cảnh, học một mô hình 3D để render ảnh ở **góc nhìn / thời điểm chưa từng thấy**.

- NeRF: cảnh là một hàm liên tục (MLP), render bằng *ray marching* → chậm (hàng trăm lần gọi MLP/pixel).
- 3DGS: cảnh là **tập hợp các Gaussian 3D tường minh**, render bằng *rasterization* (chiếu xuống ảnh rồi trộn alpha) → nhanh, real-time (≥100 FPS).
- SplatAD: mở rộng 3DGS cho xe tự hành: **nhiều camera + lidar, cảnh động (xe chạy), hiệu ứng rolling shutter**.

---

## 2. 3D Gaussian Splatting

### 2.1 Sơ đồ pipeline

```mermaid
flowchart LR
    A["Ảnh đa góc nhìn<br/>N × H × W × 3"] --> B["SfM (COLMAP)"]
    B -->|"K, pose [R|t] mỗi ảnh"| E
    B -->|"Point cloud thưa<br/>P × (xyz, rgb)"| C["Khởi tạo Gaussian"]
    C -->|"M Gaussian<br/>(μ, s, q, α, SH)"| D[("Tập Gaussian<br/>tham số học được")]
    D --> E["Chiếu 3D→2D<br/>(EWA splatting)"]
    E -->|"μ' 2D, Σ' 2×2, depth,<br/>bán kính, màu theo hướng nhìn"| F["Chia tile 16×16<br/>+ sắp xếp theo depth"]
    F -->|"Danh sách Gaussian<br/>đã sort cho từng tile"| G["Alpha blending<br/>(rasterize)"]
    G -->|"Ảnh render Ĉ<br/>H × W × 3"| H["Loss<br/>0.8·L1 + 0.2·D-SSIM"]
    A -->|"Ảnh thật C"| H
    H -->|"Gradient"| D
    H -->|"‖∇μ'‖ trung bình"| I["Adaptive Density Control<br/>clone / split / prune"]
    I -->|"Thêm / bớt Gaussian"| D
```

### 2.2 Input / Output từng khối

| # | Khối | Input | Output | Ghi chú |
|---|------|-------|--------|---------|
| 0 | **Capture** | Cảnh thật | N ảnh (video → trích frame) | Cần phủ đủ góc nhìn, không mờ, phơi sáng ổn định |
| 1 | **SfM – COLMAP** | N ảnh RGB | Nội tham số **K** (fx, fy, cx, cy), pose camera-to-world **T_i ∈ SE(3)** mỗi ảnh, point cloud thưa **P × (xyz, rgb)** | Feature extraction (SIFT) → matching → incremental mapping → bundle adjustment. Trong nerfstudio: `ns-process-data` → `transforms.json` + `sparse_pc.ply` |
| 2 | **Khởi tạo** | Point cloud P điểm | M = P Gaussian: **μ** = xyz; **scale s** = log(khoảng cách TB tới 3 điểm gần nhất); **q** = (1,0,0,0); **α** = sigmoid⁻¹(0.1); **SH DC** từ rgb, SH bậc cao = 0 | Mỗi Gaussian có 3+3+4+1+48 = **59 số thực** (SH bậc 3: 16 hệ số × 3 kênh) |
| 3 | **Tập Gaussian (tham số)** | — | μ ∈ ℝ^{M×3}, s ∈ ℝ^{M×3}, q ∈ ℝ^{M×4}, α ∈ ℝ^{M}, SH ∈ ℝ^{M×16×3} | Hiệp phương sai 3D: **Σ = R S Sᵀ Rᵀ** (R từ quaternion, S = diag(exp(s))) → luôn bán xác định dương |
| 4 | **Chiếu (projection)** | Gaussian + camera (W2C **W**, **K**) | Tâm 2D μ' (M×2), hiệp phương sai 2D **Σ' = J W Σ Wᵀ Jᵀ** (M×2×2, J = Jacobian của phép chiếu phối cảnh), depth (M), bán kính 3σ (M), màu RGB = SH(hướng nhìn) (M×3) | Loại Gaussian ngoài frustum. Cộng 0.3 vào đường chéo Σ' (low-pass filter) |
| 5 | **Tile binning + sort** | μ', bán kính, depth | Với mỗi tile 16×16 pixel: danh sách Gaussian chạm tile, **sắp xếp gần → xa** | Mỗi Gaussian được nhân bản cho mọi tile nó chạm; key 64-bit = (tile_id ≪ 32) \| depth → 1 lần radix sort trên GPU |
| 6 | **Alpha blending** | Danh sách đã sort mỗi tile | Ảnh **Ĉ (H×W×3)**, alpha (H×W), depth (tuỳ chọn) | **Ĉ(p) = Σᵢ cᵢ αᵢ Πⱼ<ᵢ (1 − αⱼ)**, với αᵢ = opacityᵢ · exp(−½ dᵀ Σ'⁻¹ d). Dừng sớm khi độ trong suốt tích lũy < 1e-4 |
| 7 | **Loss** | Ĉ, C (ảnh thật) | Scalar L = (1−λ)·L1 + λ·(1−SSIM), λ = 0.2 | Toàn bộ pipeline khả vi → gradient chảy về μ, s, q, α, SH |
| 8 | **Adaptive Density Control** | Gradient vị trí 2D tích lũy, scale, opacity | Tập Gaussian mới | Mỗi 100 bước (từ bước 500 → 15k): **clone** Gaussian nhỏ có gradient lớn (vùng thiếu chi tiết), **split** Gaussian lớn có gradient lớn thành 2 Gaussian nhỏ hơn (scale / 1.6), **prune** Gaussian có α < 0.005 hoặc quá to. **Reset opacity** mỗi 3000 bước |
| 9 | **Output cuối** | — | File `.ply` chứa ~1–6 triệu Gaussian; render real-time từ góc nhìn bất kỳ | Xem bằng viewer nerfstudio, SuperSplat (web), v.v. |

Lịch huấn luyện chuẩn: 30.000 bước, Adam, mỗi bước 1 ảnh; bậc SH tăng dần 0→3 (mỗi 1000 bước);
learning rate của μ giảm theo hàm mũ từ 1.6e-4 → 1.6e-6 (nhân với bán kính cảnh).

### 2.3 Ánh xạ sang code

| Khối | gsplat (bài lab garden) | nerfstudio `splatfacto` |
|------|-------------------------|-------------------------|
| 1 SfM | dữ liệu COLMAP có sẵn, `datasets/colmap.py::Parser` | `ns-process-data video/images` |
| 2–3 Khởi tạo, tham số | `simple_trainer.py::create_splats_with_optimizers` | `SplatfactoModel.populate_modules` |
| 4–6 Render | `gsplat.rasterization(means, quats, scales, opacities, colors, viewmats, Ks, W, H)` | `SplatfactoModel.get_outputs` (gọi gsplat) |
| 7 Loss | `simple_trainer.py::train` | `SplatfactoModel.get_loss_dict` |
| 8 Densify | `gsplat.DefaultStrategy` (hoặc `MCMCStrategy`) | `strategy` trong config `splatfacto` |

`splatfacto` = cách nerfstudio đóng gói 3DGS (dùng thư viện gsplat bên dưới), thêm viewer, dataparser, và các lệnh `ns-train / ns-render / ns-export`.

---

## 3. SplatAD

SplatAD giữ ý tưởng 3DGS (Gaussian + rasterize theo tile), nhưng thêm 4 thứ cho lái xe tự động:
1. **Cảnh động**: tách nền tĩnh và các *actor* (xe) chuyển động theo bounding box.
2. **Render lidar** bằng rasterization trong toạ độ cầu (azimuth, elevation), ra depth, cường độ (intensity), xác suất mất tia (ray drop).
3. **Rolling shutter** cho cả camera và lidar (ảnh/quét không chụp tức thời, xe đang chạy nhanh).
4. **Bộ giải mã (decoder) học được** thay cho Spherical Harmonics: mô hình hiệu ứng phụ thuộc hướng nhìn và khác biệt giữa các camera.

### 3.1 Sơ đồ pipeline

```mermaid
flowchart TB
    subgraph IN["Input (1 sequence PandaSet ~8 s, 80 frame)"]
        I1["6 camera<br/>1920×1080, 10 Hz"]
        I2["Lidar Pandar64<br/>điểm (xyz, t, intensity)"]
        I3["Pose ego + calib cảm biến"]
        I4["3D box actor theo thời gian<br/>(nhãn hoặc tracker)"]
    end
    IN --> P["Dataparser (PandaSet)<br/>chuẩn hoá toạ độ, tách quỹ đạo actor,<br/>chia train/eval (~1 frame mỗi 2)"]
    P --> INIT["Khởi tạo từ lidar<br/>≤2M điểm nền + 500 điểm/actor + 60k ngẫu nhiên<br/>màu lấy từ ảnh gần nhất"]
    INIT --> G[("Gaussian nền tĩnh + Gaussian actor<br/>(μ, s, q, o, f_rgb ∈ ℝ³, f ∈ ℝ¹³)")]
    I4 --> POSE["Pose actor T_a(t)<br/>+ offset học được, vận tốc"]
    G --> COMP["Ghép cảnh tại thời điểm t<br/>Gaussian actor: box-frame → world"]
    POSE --> COMP
    COMP --> CAM["Nhánh CAMERA<br/>chiếu phối cảnh + rolling shutter<br/>tile 16×16 → rasterize RGB + feature"]
    COMP --> LID["Nhánh LIDAR<br/>chiếu toạ độ cầu (φ, ω, r) + rolling shutter<br/>tile 32 azimuth × 8 kênh → rasterize feature + range"]
    CAM --> DEC["CNN decoder<br/>(feature, hướng tia, embedding camera)<br/>→ affine M, b: I = M ⊙ F_rgb + b"]
    LID --> MLP["MLP 2 lớp<br/>→ intensity, P(ray drop)"]
    DEC --> OUTC["Ảnh RGB"]
    LID --> OUTD["Range (depth) mỗi tia"]
    MLP --> OUTL["Point cloud lidar giả lập"]
    OUTD --> OUTL
    OUTC --> LOSS["Loss tổng"]
    OUTL --> LOSS
    LOSS -->|"gradient + MCMC densification"| G
```

### 3.2 Input / Output từng khối

| # | Khối | Input | Output | Ghi chú |
|---|------|-------|--------|---------|
| 0 | **Dữ liệu PandaSet** | — | 103 sequence × 80 frame (8 s, 10 Hz). Mỗi frame: 6 ảnh camera (front, front_left, front_right, left, right, back), 1 quét lidar Pandar64 (+ PandarGT phía trước), pose ego, cuboid 3D có nhãn (28 lớp), 76/103 sequence có semantic segmentation cho điểm lidar (42 lớp) | Cấu trúc thư mục: `pandaset/<seq>/{camera/<cam>/NN.jpg, lidar/NN.pkl.gz, annotations/{cuboids,semseg}/NN.pkl.gz, meta/}` |
| 1 | **Dataparser** (`pandaset_dataparser.py`) | Thư mục sequence, danh sách camera/lidar | Camera (K, pose, thời điểm), lidar (điểm, thời điểm từng điểm), **quỹ đạo actor** (box + pose theo t), split train/eval | Chỉ lấy actor **không đứng yên** thuộc 17 lớp xe cứng (Car, Bus, Bicycle…). **Người đi bộ (`Pedestrian`, `Pedestrian with Object`) chỉ được thêm khi `include_deformable_actors=True` — mặc định là `False`**. Train ≈ 50% frame (rải đều), eval = phần còn lại |
| 2 | **Khởi tạo** | Điểm lidar, box actor, ảnh | Gaussian nền (≤2M từ lidar), Gaussian actor (500 điểm ngẫu nhiên trong mỗi box, lưu trong **toạ độ của box**), 60k Gaussian ngẫu nhiên (nửa trong tầm lidar, nửa ở xa tới 10 km cho bầu trời/xa) | Scale = 20% khoảng cách TB tới 3 điểm gần nhất, opacity 0.5 |
| 3 | **Tham số Gaussian** | — | μ, s, q, opacity o, **f_rgb ∈ ℝ³** (màu cơ bản), **f ∈ ℝ¹³** (feature dùng cho cả hiệu ứng hướng nhìn và tính chất lidar); ID cố định: thuộc nền hay actor nào | Không còn SH. Mỗi cảm biến có **embedding 8 chiều** học được (bù khác biệt màu giữa camera) |
| 4 | **Pose actor** | Box theo thời gian (nhãn) | T_a(t) ∈ SE(3) đã hiệu chỉnh (offset học được) + vận tốc tuyến tính/góc | Actor được coi là **vật cứng** (rigid) — giới hạn chính của paper |
| 5 | **Ghép cảnh tại t** | Gaussian nền, Gaussian actor, T_a(t) | Toàn bộ Gaussian trong toạ độ world tại thời điểm t, kèm vận tốc mỗi Gaussian | Vận tốc dùng cho rolling shutter |
| 6 | **Nhánh camera** | Gaussian tại t, camera (K, pose, vận tốc, thời gian rolling shutter) | Ảnh feature (H×W×(3+13)), alpha, depth | Giống 3DGS (chiếu + tile 16×16 + sort + alpha blend), thêm: bounding box hình chữ nhật 3σ; dịch tâm Gaussian theo **vận tốc pixel × thời điểm đọc dòng** (rolling shutter); EWA antialiasing |
| 7 | **CNN decoder** | Ảnh feature, hướng tia mỗi pixel, embedding camera | Ma trận affine M, b mỗi pixel → **RGB = M ⊙ F_rgb + b** | Paper: CNN cho texture mặt đường tốt hơn MLP từng pixel |
| 8 | **Nhánh lidar** | Gaussian tại t, cấu hình lidar (góc azimuth/elevation của từng tia, thời gian từng điểm) | Mỗi tia: **range** (kỳ vọng khi train, **median** khi suy luận), feature | Chiếu sang toạ độ cầu (φ, ω, r); tile = 32 điểm azimuth × 8 kênh elevation (theo phân bố tia không đều của Pandar64); rolling shutter: r_rs = r + v_r·t |
| 9 | **MLP lidar** | Feature + hướng tia | **Intensity**, **xác suất ray drop** | 2 lớp, 32 nơ-ron ẩn |
| 10 | **Loss** | Ảnh render/thật, lidar render/thật | L = 0.8·L1 + 0.2·SSIM + 0.1·L_depth + 0.1·L_line-of-sight + 1.0·L_intensity + 0.1·BCE_raydrop + L_MCMC | L_los phạt opacity nằm **trước** điểm lidar đo được (không khí phải trống) |
| 11 | **Densification** | Opacity, gradient | Thêm/bớt Gaussian theo **MCMC** (Kheradmand et al.), tối đa 5M | Thay cho clone/split/prune của 3DGS gốc |
| 12 | **Output** | Pose/thời điểm mới | Ảnh 6 camera + point cloud lidar giả lập, real-time; chỉnh sửa được: **dịch làn (lane shift)**, dịch/xoá actor | Huấn luyện 30k bước ≈ 1 giờ trên A100 (bắt đầu ở ảnh /4, tăng độ phân giải ở bước 3k và 6k) |

Kết quả paper (novel view, PandaSet): PSNR 26.76 dB (NeuRAD 25.80); render camera ~121 MP/s (NeuRAD ~10 MP/s).

### 3.3 So sánh nhanh 3DGS vs SplatAD

| | 3DGS | SplatAD |
|---|------|---------|
| Cảm biến | 1 loại camera | Nhiều camera + lidar |
| Cảnh | Tĩnh | Nền tĩnh + actor động (rigid) theo box |
| Pose | Từ COLMAP | Từ GPS/IMU + calib của xe; box actor từ nhãn |
| Khởi tạo | Point cloud SfM | Point cloud lidar |
| Màu | Spherical Harmonics bậc 3 | f_rgb + feature 13D → CNN decoder + embedding cảm biến |
| Hiệu ứng cảm biến | Không | Rolling shutter camera & lidar, intensity, ray drop |
| Densification | Clone/split/prune | MCMC |
| Loss | L1 + D-SSIM | + depth, line-of-sight, intensity, ray drop |

---

## 4. Vì sao **người** và **đường** là điểm yếu của SplatAD? (cơ sở cho việc lọc scene)

### Người (pedestrian)
1. **Mặc định không được mô hình hoá như actor** (`include_deformable_actors=False`) → người đi bộ bị học như *một phần của nền tĩnh*. Người di chuyển ⇒ Gaussian phải "trung bình hoá" nhiều vị trí → **bóng mờ (ghosting), vệt kéo dài, hoặc biến mất** ở frame eval.
2. Nếu bật `include_deformable_actors=True`, người được xem như **vật cứng trong box** → tay/chân chuyển động vẫn không mô hình được (paper thừa nhận: "limited to modeling all dynamic actors as rigid").
3. Người nhỏ, ít điểm lidar, thường bị che khuất → khởi tạo kém.

### Đường (road)
1. Mặt đường **ít texture**, vạch kẻ đường lặp lại → khó khớp, dễ mờ vạch kẻ.
2. Đường được nhìn **ở góc rất xiên** và chỉ từ **một quỹ đạo** (làn xe đang chạy) → khi **dịch làn 2–3 m (lane shift)**, chất lượng giảm mạnh (paper: FID ở lane shift 3 m của SplatAD còn kém NeuRAD).
3. Xe chạy nhanh → motion blur, rolling shutter; đoạn đường bị xe khác che → thiếu quan sát.
4. Lidar thưa dần theo khoảng cách → phần đường xa khởi tạo kém.

### Chiến lược lọc (hiện thực trong `road_geometry/splatad_tools/`)
- **Bước A (không cần GPU)**: thống kê từ nhãn PandaSet cho cả 103 sequence → chọn sequence **nhiều người đi bộ di chuyển gần xe**, **nhiều mặt đường / vạch kẻ**, xe chạy nhanh hoặc rẽ.
- **Bước B (GPU)**: train SplatAD trên các sequence ứng viên (+ 1 sequence "dễ" để đối chứng).
- **Bước C**: render ảnh eval + ảnh dịch làn, phân đoạn ngữ nghĩa (SegFormer, Cityscapes) để lấy mask *người* và *đường*, tính **PSNR/SSIM trong từng vùng** và độ nhất quán mask (IoU) giữa ảnh render và ảnh thật → đánh dấu scene có vấn đề.
