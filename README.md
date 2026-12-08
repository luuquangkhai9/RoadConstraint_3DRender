# Phase 3 – 3D Neural Rendering: độ sâu / hình học mặt đường với SplatAD

Trọng tâm của dự án là **thí nghiệm giải quyết bài toán độ sâu và hình học mặt đường** của SplatAD (PandaSet scene 084, model chốt `r13`).
Phần 3DGS & SplatAD gốc chỉ là bước làm quen, để riêng một chỗ.

Máy local không có GPU NVIDIA: bước cần GPU chạy trên **Kaggle** (GPU T4 x2, Internet On) hoặc **server GPU riêng** qua SSH.

## Cấu trúc thư mục

```
familiarization/            Phần làm quen 3DGS & SplatAD gốc
  notebooks/                gsplat garden (bài lab), 01 splatfacto cảnh tự quay, 02 SplatAD PandaSet
  docs/                     01 kiến trúc 3DGS & SplatAD (md + html)
road_geometry/              Đề tài: độ sâu / hình học mặt đường (phần cốt lõi)
  splatad_tools/            mã chính: vá SplatAD (splatad_e2.py), bản đồ độ cao + D* (ground_probe.py), đo đạc
  assets/                   road_masks_084.npz (mask đường SegFormer, train cần)
  server/                   chạy trên server (paper_run.py, setup_env.sh, ...) + script đẩy / kéo / sao lưu từ máy (*.ps1, backup_server.py)
  lanecheck/                vòng dịch làn r6–r16: train.sh, đo lc.sh / ev.sh / diag.sh, kéo về bằng lanecheck.ps1
  notebooks/                03–04: độ sâu 084, chẩn đoán mặt đất (Kaggle)
  docs/                     03 báo cáo (ràng buộc độ sâu và hình học mặt đường); phan_tich_03 (script phân tích, dựng hình)
  presentation/             script vẽ hình + thao tác Canva; slide chính 3DRoad_Constraint_LuuQuangKhai.pptx (không lên git)
server_results/  e2_084_result/  e3_084_10ktrain_result/   dữ liệu kết quả (không lên git, giữ ở gốc)
```

## Phần 1. Làm quen 3DGS & SplatAD (`familiarization/`)

| # | Deliverable | File | Trạng thái |
|---|-------------|------|-----------|
| 1 | Hiểu & phác thảo kiến trúc 3DGS và SplatAD | [docs/01_kien_truc_3DGS_SplatAD.md](familiarization/docs/01_kien_truc_3DGS_SplatAD.md) | Xong (sơ đồ Mermaid + bảng) |
| 2 | Input/output từng khối trong pipeline | cùng file trên, mục 2.2 và 3.2 | Xong |
| 3 | Chạy 3DGS (nerfstudio) trên cảnh tự capture, có video demo | [01_nerfstudio_splatfacto_custom_kaggle.ipynb](familiarization/notebooks/01_nerfstudio_splatfacto_custom_kaggle.ipynb) | Cần bạn quay video + chạy trên Kaggle |
| 4 | Chạy SplatAD trên PandaSet, lọc scene có vấn đề về người & đường | [02_splatad_pandaset_kaggle.ipynb](familiarization/notebooks/02_splatad_pandaset_kaggle.ipynb) + script trong [road_geometry/splatad_tools/](road_geometry/splatad_tools/) (`pandaset_tools.py`, `render_eval.py`, `eval_regions.py`) | Cần chạy trên Kaggle |
| (bài lab) | gsplat trên cảnh garden | [gsplat_garden_kaggle.ipynb](familiarization/notebooks/gsplat_garden_kaggle.ipynb) | Đã có |

### Thứ tự làm

1. Đọc `familiarization/docs/01_...md`, đối chiếu với code `gsplat/examples/simple_trainer.py` (bài lab garden).
2. **Quay video** căn phòng/vật thể theo hướng dẫn ở mục 0 của notebook 01 → upload thành Kaggle Dataset → chạy notebook 01 → lấy `demo_*.mp4`.
3. Notebook 02, **bước A** (thống kê 103 sequence, không cần GPU) → có ngay danh sách scene ứng viên.
4. Notebook 02, **bước B + C** bằng *Save & Run All* (chạy ngầm nhiều giờ) → `region_report/scene_summary.csv` + ảnh minh hoạ + video.


## Phần 2. Đề tài: độ sâu / hình học mặt đường (`road_geometry/`)

| # | Deliverable | File | Trạng thái |
|---|-------------|------|-----------|
| 4b | Độ sâu SplatAD scene 084 (6 camera): video RGB \| độ sâu, sai số độ sâu mặt đường so với lidar, độ phủ lidar (vùng mù sát xe), so sánh camera | [03_splatad_depth_084_kaggle.ipynb](road_geometry/notebooks/03_splatad_depth_084_kaggle.ipynb) | Cần chạy trên Kaggle (dùng checkpoint 084 đã có) |
| 4c | Đề xuất 3 method cải tiến SplatAD cho lỗi mặt đường vùng gần xe + kế hoạch thí nghiệm | Tài liệu đề xuất đã gỡ; phương pháp cuối và kết quả ở [docs/03](road_geometry/docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md) | Xong |
| 4d | Bước 0 của đề xuất: chẩn đoán trên checkpoint 084 (Gaussian dưới mặt đất, độ sâu không lệch, độ sâu mặt đất cả vùng mù lidar) | [04_splatad_ground_diag_084_kaggle.ipynb](road_geometry/notebooks/04_splatad_ground_diag_084_kaggle.ipynb) | Cần chạy trên Kaggle (dùng checkpoint 084 đã có) |
| 4e | Thí nghiệm **E2 / E3** (giám sát độ sâu mặt đường D\*, bỏ init dưới đất, loss dẹt + pháp tuyến, cùng các biến thể đã thử: điểm giả, neo mềm, miễn phạt độ đục…) | Mô tả và kết quả ở [báo cáo docs/03](road_geometry/docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md) (mục 7); notebook Kaggle 05/06 và mã các biến thể đã gỡ, mã hiện tại chỉ giữ các thành phần của `r13` | Xong; kết quả cũ ở `e2_084_result/`, `e3_084_10ktrain_result/`, `server_results/paper_084/` |
| 4g | **Chế độ bài báo trên server GPU riêng** (RTX 6000 Ada 48 GB, SSH): train đúng điều kiện bài báo SplatAD (30001 bước, tối đa 5 triệu Gaussian) các run `base`, `r1`, `r15`, `r16` (= cấu hình `r13`), đo + so sánh + hình/video | [road_geometry/server/](road_geometry/server/README.md) | Kết quả cũ ở `server_results/paper_084/`; chạy lại ra `paper_084_r13/` |
| 4h | **Báo cáo** *Ràng buộc độ sâu và hình học mặt đường cho SplatAD* (văn phong bài báo): phương pháp, thiết lập, kết quả độ sâu / hình học / chất lượng ảnh, ablation, hạn chế | [docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md](road_geometry/docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md) | Xong (số liệu từ `server_results/`) |
| 4i | **Vòng dịch làn + model chốt `r13`**: đo độ sâu mặt đường khi dịch làn −3..+3 m, chẩn đoán nguyên nhân (Gaussian rộng, độ sâu theo tâm), thêm loss độ rộng Gaussian + camera ảo | [road_geometry/lanecheck/](road_geometry/lanecheck/) + mục 6.2, 7.6–7.7 của [docs/03](road_geometry/docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md) | Xong; kết quả ở `server_results/lanecheck/` |

### Mã chính: `road_geometry/splatad_tools/`

| Script | Chạy bằng | Việc |
|---|---|---|
| `pandaset_tools.py stats` | Python bất kỳ (pandas, remotezip, requests) | Tải ~0.3 GB nhãn từ zip PandaSet 44.5 GB trên HuggingFace (HTTP range, không tải cả file), tính chỉ số người/đường cho 103 sequence |
| `pandaset_tools.py download` | như trên | Tải đầy đủ một vài sequence (camera + lidar) để train |
| `render_eval.py` | Python của môi trường neurad-studio | Nạp model SplatAD, ghi ảnh eval (thật/render) + ảnh dịch làn |
| `eval_regions.py` | Python có torch + transformers | SegFormer tách vùng người/đường → PSNR/SSIM/IoU theo vùng → gắn cờ scene |
| `render_depth.py` | Python của môi trường neurad-studio | Render RGB + độ sâu (cả khi dịch làn) cho một hoặc nhiều camera theo thời gian, chiếu lidar thật vào ảnh. Chẩn đoán: model render lại lidar theo đúng tia thật, đường cong độ đục của tia camera, độ sâu trung vị |
| `depth_report.py` | Python có torch + transformers + matplotlib | Mỗi camera: video RGB \| độ sâu (thang màu *Depth (m)*), sai số độ sâu vùng đường so với lidar, độ phủ lidar, PSNR, độ phẳng mặt đường khi dịch làn, **chẩn đoán nguyên nhân sai** (mặt đường trong suốt / Gaussian chắn trước / ED bị kéo; camera vs lidar do model render). Bảng + biểu đồ so sánh các camera |
| `ground_probe.py` | Python của môi trường neurad-studio | Bản đồ độ cao mặt đất từ lidar train gộp; đếm Gaussian dưới mặt đất; mỗi frame render đầy đủ / tắt Gaussian dưới đất / độ sâu không lệch (giao tia–mặt phẳng); độ sâu mặt đất D* ở mọi pixel. `--map-split eval --split eval`: đo độc lập với dữ liệu train |
| `ground_report.py` | Python có torch + transformers + matplotlib | Mask đường SegFormer; tỉ lệ pixel sai / mảng sáng / thủng theo khoảng cách cho 4 cách tính độ sâu; video 6 ô; `verdict.md` kết luận từng nguyên nhân |
| `road_masks.py` | Python có torch + transformers | Mask mặt đường SegFormer cho mọi ảnh camera của 1 sequence (1/4 độ phân giải) → dùng cho E2/E3. `--preview`: ảnh gốc \| segment map đủ lớp \| mask được dùng |
| `splatad_e2.py` | Python của môi trường neurad-studio | Train SplatAD với ràng buộc mặt đường `r13`, vá model trong tiến trình; phần sau `--` là lệnh train gốc. Các thành phần (mỗi phần bật/tắt riêng): (1) loss độ sâu mặt đường theo D\*, (2) bỏ `close_points` dưới đất, (3) loss dẹt + pháp tuyến theo bản đồ độ cao, (4a) loss độ rộng Gaussian ở dải mặt đường và dưới đất, (4b) camera ảo dịch ngang một phía. Ghi `road_prior.npz` |
| `road_flatness.py`, `nvs_check.py` | Python của môi trường neurad-studio | Đo mặt đường khi dịch làn (thủng, lệch độ cao, lồi lõm, pháp tuyến) và các phép đo bổ sung (độ sâu so với lidar eval, PSNR theo vùng) |
| `e3_visuals.py` | `render`: Python của môi trường neurad-studio; `compose`: Python có matplotlib + imageio-ffmpeg | Hình minh hoạ: lidar thuộc đường, mặt đường, cách tính loss, depth D\* / lidar / render, so sánh gốc / r1 / r13, video có dịch làn và PSNR vùng đường |
| `e2_compare.py` | Python có pandas + matplotlib | So sánh nhiều model trên kết quả `ground_report.py` + `render_eval.py` → `compare.md` kèm kết luận theo tiêu chí thành công |

## Ghi chú chung khi chạy notebook Kaggle

### Chạy thử trước, chạy thật sau

Mỗi notebook có biến `QUICK_TEST` ở ô cấu hình đầu tiên (mặc định `True`):
1. **Chạy thử (tương tác):** cấu hình rất nhỏ, chạy hết mọi ô để dò lỗi. Notebook 01 ~30–40 phút, notebook 02 ~1–1,5 giờ (chủ yếu là cài đặt). Kết quả có hậu tố `_quick`/`-quick`.
2. **Chạy thật:** khi không còn lỗi, đổi `QUICK_TEST = False` → *Save Version → Save & Run All*.

### Lưu ý

- Nhãn PandaSet là file **pickle**: đọc pickle có thể chạy code tuỳ ý → nên chạy `stats` trên Kaggle, không chạy trên máy cá nhân.
- **Tạm dừng & chạy tiếp:** cả hai notebook lưu checkpoint vào `/kaggle/working` (mỗi 2000 bước). Phải tắt máy → *Quick Save* (Advanced Settings: luôn lưu output) → lần sau thêm output đó làm Input, điền `RESUME_FROM`, chạy *Save & Run All*. Chi tiết ở mục "Tạm dừng & chạy tiếp" trong từng notebook.
- Môi trường Python 3.10 + CUDA 11.8 được tạo bằng micromamba trong `/tmp` → mất khi phiên Kaggle kết thúc, phải cài lại mỗi phiên (~20–30 phút).
- Đo trên Kaggle T4: train SplatAD ~1 giờ/sequence (10001 bước, 6 camera, 2 GPU chạy song song), render eval + FID ~45 phút/sequence. Mặc định `TOP_K = 2` (5 sequence, ~7–8 giờ); `TOP_K = 1` (3 sequence) ~4.5 giờ. `ITERS = 30001` cho kết quả cuối. Nếu hết VRAM: giảm camera (`CAMERAS = "front front_left front_right"`).
- **Server GPU riêng:** chế độ bài báo (30001 bước, tối đa 5 triệu Gaussian) chạy trên server qua SSH, không giới hạn 12 giờ. Xem [road_geometry/server/README.md](road_geometry/server/README.md): đẩy code bằng `road_geometry\server\push_to_server.ps1`, chạy `setup_env.sh` rồi `paper_run.py`, kéo kết quả về bằng `road_geometry\server\pull_from_server.ps1`. Mọi lệnh PowerShell / Python trên máy chạy từ **thư mục gốc repo** (nơi có `server_results/`).
- Ngưỡng gắn cờ trong `eval_regions.py` là heuristic → hiệu chỉnh bằng sequence đối chứng và luôn xem ảnh minh hoạ.
