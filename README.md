# Ràng buộc độ sâu và hình học mặt đường cho SplatAD

Phase 3 – 3D Neural Rendering. Dữ liệu: PandaSet, scene 084.

SplatAD render ảnh camera rất giống ảnh thật, nhưng độ sâu của mặt đường gần xe lại sai nặng: tia camera đi xuyên qua mặt đường, và màu đường lấy từ các Gaussian nằm dưới đất hoặc ở rất xa. Dự án này thêm cho SplatAD một bộ ràng buộc mặt đường. Kiến trúc, cách render và định dạng checkpoint giữ nguyên. Bộ ràng buộc gồm năm thành phần:

| Ký hiệu | Thành phần |
|---|---|
| D | Giám sát độ sâu cho mọi pixel đường, với độ sâu tham chiếu D\* lấy từ bản đồ độ cao dựng bằng lidar (phủ cả vùng mù lidar) |
| I | Bỏ các điểm khởi tạo ngẫu nhiên nằm dưới mặt đất |
| G | Loss dẹt và loss pháp tuyến cho Gaussian mặt đường |
| W | Giới hạn độ rộng của Gaussian mặt đường và của Gaussian nằm dưới mặt đường |
| V | Giám sát độ sâu một phía ở camera ảo dịch ngang (góc nhìn không có ảnh thật) |

**Báo cáo đầy đủ:** [road_geometry/docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md](road_geometry/docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md). Báo cáo trình bày phân tích lỗi, phương pháp, thiết lập, kết quả, ablation và hạn chế.

## Kết quả chính

Đo trên frame đánh giá, huấn luyện như bài báo SplatAD (30 001 bước, tối đa 5 triệu Gaussian, 6 camera).

| Chỉ số | SplatAD | Đề xuất |
|---|---|---|
| Pixel đường sai độ sâu >15%, 0–10 m, tư thế camera thật | 62,6% | **0,1%** |
| Pixel đường sai độ sâu >15%, 54 góc nhìn dịch làn 0 đến ±3 m | 67,9% | **7,8%** |
| Điểm lidar thật trên mặt đường, 1–10 m, sai >15% | 65,3% | **0,1%** |
| Lệch pháp tuyến bề mặt render, trung vị | 62,2° | **4,6°** |
| PSNR / PSNR vùng đường (dB) | 24,17 / 28,18 | **24,20 / 28,51** |
| LPIPS | **0,262** | 0,277 |

**Giới hạn:**
- LPIPS tăng 0,0148, vượt ngưỡng 0,01 đặt trước khi chạy, vì mặt đường render ra mịn hơn ảnh thật.
- Mọi kết quả thuộc một scene và một seed.
- Cấu hình cuối được chọn sau khi đã xem kết quả trên chính tập đánh giá.

Chi tiết ở mục 8 của báo cáo.

## Cấu trúc thư mục

```
familiarization/              Làm quen 3DGS và SplatAD gốc
  docs/                       01: kiến trúc 3DGS và SplatAD
  notebooks/                  gsplat garden, 01 splatfacto cảnh tự quay, 02 SplatAD trên PandaSet (Kaggle)
road_geometry/                Đề tài: độ sâu và hình học mặt đường
  splatad_tools/              Mã chính: huấn luyện có ràng buộc, bản đồ độ cao + D*, các phép đo
  assets/                     road_masks_084.npz: mask đường SegFormer mà bước huấn luyện cần
  server/                     Chạy trên server GPU, cùng các script đẩy, kéo và sao lưu chạy ở máy
  lanecheck/                  Huấn luyện mô hình đề xuất, đo độ sâu khi dịch làn, chẩn đoán
  notebooks/                  03 độ sâu scene 084, 04 chẩn đoán mặt đất (Kaggle)
  docs/                       Báo cáo 03 + phan_tich_03/ (script phân tích và dựng hình của báo cáo)
server_results/               Kết quả kéo từ server (không đưa lên git)
e2_084_result/, e3_084_10ktrain_result/   Kết quả chạy trên Kaggle (không đưa lên git)
```

## Tên run

Thư mục kết quả và lệnh dùng tên run. Bảng đầy đủ cho mọi cấu hình ablation nằm ở Phụ lục B của báo cáo.

| Run | Cấu hình |
|---|---|
| `base` | SplatAD gốc |
| `r1` | D+G (có I) |
| `r13` | **Đề xuất** D+G+W+V (có I) |

Mã hiện tại chỉ còn các thành phần D, I, G, W, V. Các biến thể đã loại trong ablation (điểm khởi tạo giả, neo mềm, miễn phạt độ đục, phạt Gaussian sâu, MCMC dài hơn) chỉ còn ở commit `a9781a2`. Kết quả của chúng vẫn nằm trong `server_results/paper_084*/`.

## Chạy lại

Máy local không có GPU NVIDIA. Bước cần GPU chạy trên server GPU riêng qua SSH (đã dùng 3× RTX 6000 Ada 48 GB) hoặc trên Kaggle. Mọi lệnh ở máy chạy từ **thư mục gốc repo**, nơi có `server_results/`. Hướng dẫn đủ bước nằm ở [road_geometry/server/README.md](road_geometry/server/README.md).

**1. Đẩy mã lên server** (máy, PowerShell; tự gõ mật khẩu SSH):

```powershell
powershell -ExecutionPolicy Bypass -File road_geometry\server\push_to_server.ps1
```

**2. Cài môi trường** (server, trong tmux):

```bash
bash ~/splatad_paper/server/setup_env.sh
```

**3. Huấn luyện và đo** (server). `paper_run.py` lo toàn bộ quy trình: tải dữ liệu, tạo mask, huấn luyện, đo mặt đường, PSNR/SSIM/LPIPS/FID, lidar, bảng so sánh, hình và video.

```bash
python3 ~/splatad_paper/server/paper_run.py run                # base + r13
python3 ~/splatad_paper/server/paper_run.py run --runs all     # base, r1, r13
```

Mỗi run mất khoảng 1 giờ trên GPU rảnh (108 phút cho mô hình đề xuất khi GPU dùng chung).

**4. Huấn luyện riêng phương pháp đề xuất và đo độ sâu khi dịch làn** (server). Trước đó, từ máy, gửi mã vào `~/splatad_paper/lanecheck` bằng `road_geometry\lanecheck\lanecheck.ps1`.

```bash
bash ~/splatad_paper/lanecheck/train.sh r13
bash ~/splatad_paper/lanecheck/lc.sh r13      # đo độ sâu khi dịch làn
```

**5. Kéo kết quả về máy** (không kèm checkpoint; thêm `-Checkpoints` để lấy checkpoint gọn):

```powershell
powershell -ExecutionPolicy Bypass -File road_geometry\server\pull_from_server.ps1
```

Cờ của từng thành phần, theo `lanecheck/train.sh` (siêu tham số đầy đủ ở Phụ lục A của báo cáo):

| Thành phần | Cờ của `splatad_e2.py` |
|---|---|
| D + I | `--e2-depth-loss True --e2-drop-ug-init True` |
| G | `--e3-flat 0.1 --e3-normal 0.1 --e3-band 0.3 --e3-floor 0.003` |
| W | `--e3-extent 0.1 --e3-extent-max 0.10` |
| V | `--vc 0.1 --vc-min 0.5 --vc-max 2.0 --vc-margin 0.05 --vc-down 4 --vc-every 1` |

Lưu ý: `--vc-margin 0.05` là ngưỡng một phía 1,05·D\*, không phải lề ảnh.

## Mã chính: `road_geometry/splatad_tools/`

| Script | Việc |
|---|---|
| `splatad_e2.py` | Huấn luyện SplatAD với các ràng buộc mặt đường. Script vá mô hình ngay trong tiến trình; phần sau `--` là lệnh train gốc. Mỗi thành phần bật hoặc tắt riêng, và script ghi ra `road_prior.npz` |
| `ground_probe.py` | Dựng bản đồ độ cao mặt đất từ lidar train, đếm Gaussian dưới đất, tính độ sâu tham chiếu D\* ở mọi pixel. Mỗi frame render ba bản: đầy đủ, tắt Gaussian dưới đất, và độ sâu không lệch |
| `road_masks.py` | Tạo mask mặt đường SegFormer cho mọi ảnh camera; `--preview` xuất ảnh gốc, segment map và mask |
| `ground_report.py` | Tính tỉ lệ pixel đường sai độ sâu theo khoảng cách, dựng video chẩn đoán và viết `verdict.md` |
| `render_depth.py`, `depth_report.py` | Render RGB và độ sâu (có cả khi dịch làn), so sánh với lidar, đo độ phủ lidar, so sánh các camera |
| `road_flatness.py` | Đo bề mặt render khi dịch làn: lỗ thủng, lệch độ cao, độ lồi lõm, pháp tuyến |
| `nvs_check.py` | Phép đo bổ sung: điểm lidar thật, PSNR theo vùng, trọng số tia nằm sau mặt đường, lidar render |
| `render_eval.py`, `eval_regions.py` | Ghi ảnh đánh giá (ảnh thật / render, dịch làn); tính PSNR, SSIM, IoU theo vùng người và vùng đường |
| `e2_compare.py` | So sánh nhiều mô hình, ra `compare.md` |
| `e3_visuals.py` | Hình minh hoạ và video so sánh các mô hình |
| `pandaset_tools.py` | Thống kê và tải sequence PandaSet từ HuggingFace (dùng HTTP range, không tải cả file zip) |

Các script đo độ sâu khi dịch làn và chẩn đoán nguyên nhân (Gaussian rộng, độ sâu theo tâm) nằm ở [road_geometry/lanecheck/](road_geometry/lanecheck/). Script dựng bảng và hình của báo cáo nằm ở [road_geometry/docs/phan_tich_03/](road_geometry/docs/phan_tich_03/).

## Phần làm quen: `familiarization/`

| Nội dung | File |
|---|---|
| Kiến trúc 3DGS và SplatAD, input/output từng khối | [docs/01_kien_truc_3DGS_SplatAD.md](familiarization/docs/01_kien_truc_3DGS_SplatAD.md) |
| gsplat trên cảnh garden (bài lab) | [gsplat_garden_kaggle.ipynb](familiarization/notebooks/gsplat_garden_kaggle.ipynb) |
| 3DGS (nerfstudio splatfacto) trên cảnh tự quay | [01_nerfstudio_splatfacto_custom_kaggle.ipynb](familiarization/notebooks/01_nerfstudio_splatfacto_custom_kaggle.ipynb) |
| SplatAD trên PandaSet, lọc scene có vấn đề về người và đường | [02_splatad_pandaset_kaggle.ipynb](familiarization/notebooks/02_splatad_pandaset_kaggle.ipynb) |

Hai notebook Kaggle của đề tài: [03](road_geometry/notebooks/03_splatad_depth_084_kaggle.ipynb) đo độ sâu scene 084 trên 6 camera, [04](road_geometry/notebooks/04_splatad_ground_diag_084_kaggle.ipynb) chẩn đoán Gaussian dưới mặt đất. Cả hai dùng checkpoint 084 đã có.

### Ghi chú khi chạy trên Kaggle

- Mỗi notebook có biến `QUICK_TEST` (mặc định `True`):
  - chạy thử với cấu hình nhỏ để dò lỗi;
  - không còn lỗi thì đổi sang `False` → *Save Version → Save & Run All*.
- Môi trường Python 3.10 + CUDA 11.8 được tạo trong `/tmp`, nên phải cài lại mỗi phiên (khoảng 20–30 phút).
- Checkpoint được lưu vào `/kaggle/working` mỗi 2000 bước. Muốn chạy tiếp: thêm output cũ làm Input và điền `RESUME_FROM`.
- Nhãn PandaSet là file pickle, có thể chạy mã tuỳ ý khi đọc. Nên chạy `pandaset_tools.py stats` trên Kaggle, không chạy trên máy cá nhân.
