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
  notebooks/                03–06: độ sâu 084, chẩn đoán mặt đất, E2, E3 (Kaggle)
  docs/                     02 đề xuất, 03 báo cáo, 04–15 câu hỏi kiến thức + nội dung slide; hinh_03, phan_tich_03
  presentation/             script vẽ hình + thao tác Canva; slide chính 3DRoad_Constraint_LuuQuangKhai.pptx (không lên git)
  archive/                  bản cũ, chỉ để tra lại: splatad_tools_kaggle/ (script thời Kaggle + build_notebooks.py),
                            server_v0/ (paper_run.py cũ), slides_v0/ (bộ dựng slide đầu tiên)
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
| 4c | Đề xuất 3 method cải tiến SplatAD cho lỗi mặt đường vùng gần xe + kế hoạch thí nghiệm | [docs/02_de_xuat_cai_tien_splatad_mat_duong.md](road_geometry/docs/02_de_xuat_cai_tien_splatad_mat_duong.md) | P2a (E2) và P1 (E3) đã cài và chạy; mục 5 có kết quả, mục 6 có giả thuyết + đề xuất vòng tiếp theo (P1', P4–P10) |
| 4d | Bước 0 của đề xuất: chẩn đoán trên checkpoint 084 (Gaussian dưới mặt đất, độ sâu không lệch, độ sâu mặt đất cả vùng mù lidar) | [04_splatad_ground_diag_084_kaggle.ipynb](road_geometry/notebooks/04_splatad_ground_diag_084_kaggle.ipynb) | Cần chạy trên Kaggle (dùng checkpoint 084 đã có) |
| 4e | Thí nghiệm **E2**: train lại 084 với giám sát độ sâu mặt đường (D\* từ bản đồ độ cao lidar, cả vùng mù) + bỏ init dưới đất + không phạt độ đục mặt đường; đối chứng E0'; so với gốc bằng bản đồ dựng từ lidar eval. Vòng 2: `e2_reg` (giữ phạt độ đục), `e2_l05` (λ 0,05), dùng lại `e2`/`e0p` từ output lần trước | [05_splatad_e2_road_depth_084_kaggle.ipynb](road_geometry/notebooks/05_splatad_e2_road_depth_084_kaggle.ipynb) | Vòng 1 xong (`e2_084_result/`); vòng 2 cần chạy trên Kaggle (T4 x2, ~3,5–4,5 giờ) |
| 4f | Thí nghiệm **E3** (mặt đường hình học): ô đường từ mask SegFormer + bản đồ độ cao lidar, điểm khởi tạo giả ở ô đường lidar không phủ, loss Gaussian dẹt + pháp tuyến theo mặt đường + neo mềm; run `e3` và `e3_nd` (không loss độ sâu), so với gốc / E2. Có segment map, lọc lidar thuộc đường, hình mặt đường, cách tính loss, depth chiếu vs GT, so sánh render, video (GT \| render \| dịch 1 m, 2 m \| độ sâu, PSNR đường) | [06_splatad_e3_road_surface_084_kaggle.ipynb](road_geometry/notebooks/06_splatad_e3_road_surface_084_kaggle.ipynb) | Đã chạy trên Kaggle (10k) và chế độ bài báo trên server (30k): E3 sửa độ sâu như E2, ảnh nhỉnh hơn E2; `e3_nd` thất bại |
| 4g | **Chế độ bài báo trên server GPU riêng** (RTX 6000 Ada 48 GB, SSH): train lại `base`, `e2`, `e3`, `e3_nd` đúng điều kiện bài báo SplatAD (30001 bước, tối đa 5 triệu Gaussian), đo + so sánh + hình/video như notebook 05/06 | [road_geometry/server/](road_geometry/server/README.md) | Đã chạy 4 run; kết quả ở `server_results/paper_084/` (tóm tắt trong road_geometry/docs/02, mục 5) |
| 4h | **Báo cáo kết quả** E2/E3 chế độ bài báo (phong cách paper): phương pháp, thiết lập, kết quả độ sâu / hình học / chất lượng ảnh, ablation, hạn chế | [docs/03_bao_cao_E2_E3_mat_duong_paper_084.md](road_geometry/docs/03_bao_cao_E2_E3_mat_duong_paper_084.md) | Xong (số liệu từ `server_results/paper_084/`) |
| 4i | **Vòng dịch làn + model chốt `r13`**: đo độ sâu mặt đường khi dịch làn −3..+3 m, chẩn đoán nguyên nhân (Gaussian rộng, độ sâu theo tâm), thêm loss độ rộng Gaussian + camera ảo | [road_geometry/lanecheck/](road_geometry/lanecheck/) + mục 5.11 của [docs/03](road_geometry/docs/03_bao_cao_E2_E3_mat_duong_paper_084.md) | Xong; kết quả ở `server_results/lanecheck/` |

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
| `splatad_e2.py` | Python của môi trường neurad-studio | Train SplatAD + E2: vá model trong tiến trình (loss độ sâu mặt đường theo D\*, bỏ `close_points` dưới đất, không phạt độ đục lớp mặt đường), mỗi phần bật/tắt riêng; phần sau `--` là lệnh train gốc. Thêm E3 (`--e3-*`): ô đường + điểm khởi tạo giả, loss dẹt / pháp tuyến / neo mềm theo bản đồ độ cao; ghi `road_prior.npz` |
| `e3_visuals.py` | `render`: Python của môi trường neurad-studio; `compose`: Python có matplotlib + imageio-ffmpeg | Hình minh hoạ E3: lidar thuộc đường + điểm giả, mặt đường, cách tính loss, depth D\* / lidar / render, so sánh gốc / E2 / E3, video có dịch làn và PSNR vùng đường |
| `e2_compare.py` | Python có pandas + matplotlib | So sánh nhiều model trên kết quả `ground_report.py` + `render_eval.py` → `compare.md` kèm kết luận theo tiêu chí thành công |
| `archive/splatad_tools_kaggle/build_notebooks.py` | Python bất kỳ | Dựng lại 6 notebook Kaggle từ bản script Kaggle cũ (lưu trữ); ghi 01, 02 vào `familiarization/notebooks/`, 03–06 vào `road_geometry/notebooks/` |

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
- **Chế độ bài báo (notebook 05, 06: `PAPER = True`)**: train đúng điều kiện bài báo SplatAD (30001 bước, tối đa 5 triệu Gaussian; lịch độ phân giải và learning rate vốn đã giống code gốc), train lại cả model gốc cùng điều kiện. ~5–6,5 giờ/run trên T4. Thứ tự: notebook 05 `PAPER = True` (train `base` + `e2`) → output làm Input cho notebook 06 `PAPER = True` (train `e3` + `e3_nd`). Train tự dừng trước giới hạn 12 giờ; run chưa xong thì chạy lại notebook với output phiên trước làm Input. Chạy thử `QUICK_TEST = True` + `PAPER = True` trước để kiểm tra VRAM ở 5 triệu Gaussian (hết bộ nhớ → giảm `PAPER_CAP`).
- **Server GPU riêng:** chế độ bài báo cũng chạy được trên server qua SSH, không giới hạn 12 giờ, không cần chia notebook. Xem [road_geometry/server/README.md](road_geometry/server/README.md): đẩy code bằng `road_geometry\server\push_to_server.ps1`, chạy `setup_env.sh` rồi `paper_run.py`, kéo kết quả về bằng `road_geometry\server\pull_from_server.ps1`. Mọi lệnh PowerShell / Python trên máy chạy từ **thư mục gốc repo** (nơi có `server_results/`).
- Ngưỡng gắn cờ trong `eval_regions.py` là heuristic → hiệu chỉnh bằng sequence đối chứng và luôn xem ảnh minh hoạ.
