# Ràng buộc độ sâu và hình học mặt đường cho SplatAD

SplatAD render ảnh camera rất giống ảnh thật, nhưng độ sâu mặt đường gần xe bị sai nặng: tia camera đi xuyên qua lớp mặt đường và lấy màu từ các Gaussian nằm dưới mặt đất hoặc ở rất xa. Dự án này bổ sung bộ ràng buộc độ sâu và hình học mặt đường trực tiếp vào quá trình huấn luyện SplatAD mà **không thay đổi kiến trúc, cách render hay định dạng checkpoint**.

## Tổng quan phương pháp

![Tổng quan phương pháp](road_geometry/docs/figs/overview.png)

Bộ ràng buộc gồm năm thành phần:

| Ký hiệu | Thành phần | Mô tả |
|---|---|---|
| `D` | Giám sát độ sâu mặt đường | Phạt `|log ED − log D*|` trên pixel đường, với `D*` là giao điểm tia camera và bản đồ độ cao lidar (phủ cả vùng mù lidar) |
| `I` | Lọc điểm khởi tạo dưới đất | Loại các điểm khởi tạo ngẫu nhiên (`close_points`) nằm sâu hơn 0,5 m dưới bản đồ độ cao |
| `G` | Loss hình học (dẹt + pháp tuyến) | Ép trục mỏng nhất của Gaussian mặt đường ≤ 3 mm và căn song song với pháp tuyến cục bộ của mặt đường |
| `W` | Loss độ rộng | Giới hạn hai trục lớn ≤ 10 cm cho Gaussian mặt đường và các Gaussian nằm dưới mặt đường |
| `V` | Camera ảo dịch ngang | Dịch ngang camera huấn luyện ±0,5–2 m và phạt một phía phần độ sâu render xa hơn `1,05·D*` |

**Báo cáo kỹ thuật đầy đủ:** [road_geometry/docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md](road_geometry/docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md) (phân tích lỗi rò mặt đường, thiết kế phương pháp, đánh giá định lượng, ablation và hạn chế).

---

## Kết quả chính

Đánh giá trên PandaSet scene `084` (tập frame đánh giá không thấy lúc huấn luyện), huấn luyện cùng điều kiện với bài báo SplatAD (30 001 bước, MCMC tối đa 5 triệu Gaussian, 6 camera):

| Chỉ số | SplatAD (`base`) | Đề xuất (`r13`) |
|---|---|---|
| Pixel đường sai độ sâu >15%, 0–10 m, tư thế camera thật (TB 3 camera) | 60,7% | **0,1%** |
| Pixel đường sai độ sâu >15%, 54 góc nhìn dịch làn 0 đến ±3 m (TB / trung vị) | 65,4% / 70,7% | **13,8% / 1,1%** |
| Điểm lidar thật trên mặt đường (Pandar64), 1–10 m, sai >15% | 64,4% | **0,1%** |
| Phần trọng số của tia nằm sau mặt đường, 1–10 m | 18,4% | **0,8%** |
| Lệch pháp tuyến bề mặt render, trung vị | 61,6° | **4,7°** |
| Độ cao bề mặt render lệch mặt đất thật, p90, dịch làn 3 m | 661 cm | **14,7 cm** |
| PSNR / PSNR vùng đường (dB) | **24,22** / 28,33 | 24,20 / **28,45** |
| LPIPS | **0,2615** | 0,2767 |
| FID dịch làn 2 m / 3 m | **82,6** / 100,9 | 83,0 / **99,1** |

**Giới hạn đã ghi nhận:**
- LPIPS tăng 0,0152 (vượt ngưỡng 0,01 đặt trước), do mặt đường render ra mịn hơn ảnh thật.
- Kết quả chính hiện đánh giá trên một scene (`084`) và một seed (`42`).
- Ở đoạn đầu cảnh (frame 0–3), góc nhìn dịch làn của `right_camera` vẫn còn lỗi báo gần.

---

## Cấu trúc mã nguồn

```text
familiarization/              Tìm hiểu 3DGS và SplatAD gốc
  docs/                       Tài liệu kiến trúc 3DGS và SplatAD
  notebooks/                  Notebook làm quen trên gsplat, nerfstudio và PandaSet

road_geometry/                Mã nguồn chính của phương pháp đề xuất
  splatad_tools/              Vá mô hình khi train (splatad_e2.py), bản đồ độ cao, mask đường và các phép đo
  assets/                     road_masks_084.npz: mask đường SegFormer phục vụ huấn luyện
  server/                     Pipeline tự động cài đặt, tải dữ liệu, huấn luyện và đánh giá trên GPU Linux
  lanecheck/                  Huấn luyện r13 và đánh giá độ sâu / hình học khi dịch làn
  notebooks/                  Notebook Kaggle tự chứa (05 train + đo r13, 03/04 chẩn đoán)
  tests/                      Unit test CPU và kiểm tra đồng bộ mã nguồn
  docs/                       Báo cáo kỹ thuật, hình minh hoạ và các script phân tích
  requirements-cpu.txt        Thư viện tối thiểu để chạy kiểm chứng trên CPU
```

---

## Cấu hình thực nghiệm và tham số

Mã nguồn hiện tại duy trì ba cấu hình chuẩn:

| Run | Cấu hình | Mô tả |
|---|---|---|
| `base` | SplatAD gốc | Tắt toàn bộ ràng buộc, huấn luyện lại làm mốc so sánh |
| `r1` | `D + I + G` | Giám sát độ sâu + lọc khởi tạo + loss hình học |
| `r13` | `D + I + G + W + V` | **Phương pháp đề xuất** (thêm loss độ rộng và camera ảo) |

> Các biến thể ablation mở rộng (điểm giả, neo mềm, miễn phạt độ đục, phạt Gaussian sâu, MCMC dài hơn) được lưu ở commit `a9781a2`.

Các cờ mặc định của [`splatad_e2.py`](road_geometry/splatad_tools/splatad_e2.py) tương ứng với cấu hình thống nhất:
- Tính `D*` theo đúng pose camera mà gsplat render (`--e2-dstar-pose viewmat`), trên bản đồ độ cao đã nâng cho khớp lidar mặt đường (`--e2-dstar-offset True`), và lấy độ dịch camera ảo từ RNG riêng (`--vc-seed 0`).

Bảng cờ chi tiết cho `r13` (được đồng bộ giữa `lanecheck/train.sh`, `server/paper_run.py`, notebook Kaggle và `README.md`):

| Thành phần | Cờ của `splatad_e2.py` |
|---|---|
| D + I | `--e2-depth-loss True --e2-drop-ug-init True` |
| G | `--e3-flat 0.1 --e3-normal 0.1 --e3-band 0.3 --e3-floor 0.003` |
| W | `--e3-extent 0.1 --e3-extent-max 0.10` |
| V | `--vc 0.1 --vc-min 0.5 --vc-max 2.0 --vc-margin 0.05 --vc-down 4 --vc-every 1` |

---

## Hướng dẫn chạy lại thực nghiệm

Mọi lệnh dưới đây chạy từ **thư mục gốc của repository**. Tuỳ hạ tầng phần cứng, bạn có thể chạy trên máy GPU Linux hoặc trên Kaggle.

### A. Máy GPU Linux (khuyến nghị)

Yêu cầu: Linux, driver NVIDIA (khuyến nghị GPU 48 GB VRAM cho trần 5 triệu Gaussian), `gcc <= 11` (hoặc `g++-11`), không cần quyền `sudo`. Hướng dẫn chi tiết hơn xem tại [road_geometry/server/README.md](road_geometry/server/README.md).

**1. Chuẩn bị bố cục thư mục làm việc (`~/splatad_paper`):**

```bash
mkdir -p ~/splatad_paper/lanecheck
cp -r road_geometry/splatad_tools road_geometry/server road_geometry/assets ~/splatad_paper/
cp road_geometry/splatad_tools/*.py road_geometry/lanecheck/*.py road_geometry/lanecheck/*.sh ~/splatad_paper/lanecheck/
```

**2. Cài đặt môi trường và biên dịch kernel SplatAD** (nên chạy trong `tmux`, mất khoảng 30–45 phút cho lần đầu):

```bash
bash ~/splatad_paper/server/setup_env.sh
```

**3. Huấn luyện và đánh giá tự động với `paper_run.py`:**

```bash
python3 ~/splatad_paper/server/paper_run.py run --quick     # chạy thử 1001 bước kiểm tra VRAM
python3 ~/splatad_paper/server/paper_run.py run             # train và đo base + r13
python3 ~/splatad_paper/server/paper_run.py run --runs all  # train và đo đủ base, r1, r13
```

Mỗi run mất khoảng 1 giờ trên GPU rảnh. Nếu GPU có ít VRAM hơn, thêm `--cap 4000000` (lưu ý ghi rõ khi báo cáo vì khác trần 5 triệu Gaussian của bài báo).

**4. Đánh giá độ sâu khi dịch làn (`lanecheck/`):**

```bash
bash ~/splatad_paper/lanecheck/train.sh r13     # bỏ qua nếu đã train r13 qua paper_run.py
cp ~/splatad_paper/work/paper_084_r13/logs/r13/road_prior.npz ~/splatad_paper/lanecheck/
bash ~/splatad_paper/lanecheck/lc.sh all        # đo độ sâu khi dịch làn cho base, r1, r13
bash ~/splatad_paper/lanecheck/lc.sh c          # chẩn đoán tâm Gaussian trung bình trên tia
bash ~/splatad_paper/lanecheck/lc.sh fig        # xuất bộ ảnh so sánh góc nhìn dịch làn
```

### B. Kaggle (2× GPU T4 miễn phí)

Dùng notebook tự chứa [05_splatad_r13_084_kaggle.ipynb](road_geometry/notebooks/05_splatad_r13_084_kaggle.ipynb) (được sinh bằng [build_r13_kaggle.py](road_geometry/notebooks/build_r13_kaggle.py)). Notebook nhúng sẵn mã `splatad_tools/`, `lane_depth_check.py`, `check_splatad.py`, mask đường `road_masks_084.npz` và bộ cờ `r13` để train và đo hai mô hình `base` (SplatAD gốc) và `r13` (đề xuất) trên 2× GPU T4 mà không cần tải mã từ GitHub hay cấu hình SSH.

**1. Mở notebook trên Kaggle:**
- Vào *Create → New Notebook → File → Import Notebook*, chọn `road_geometry/notebooks/05_splatad_r13_084_kaggle.ipynb`.
- Trong *Settings*: chọn Accelerator **GPU T4 x2** và bật **Internet: On**.

**2. Chạy thử kiểm tra môi trường và VRAM:**
- Giữ `QUICK_TEST = True` (mặc định), rồi nhấn **Run All** (1001 bước, chỉ `r13`, đo 2 frame; cài môi trường mất khoảng 30–45 phút, train khoảng 30–40 phút).
- Kiểm tra log có các dòng `==> TẤT CẢ OK, train được`, `[E3] bước …`, `[VC] bước …` và không có `out of memory`.

**3. Chạy huấn luyện đầy đủ:**
- Đổi `QUICK_TEST = False`, chọn `MODE` phù hợp rồi nhấn **Save Version → Save & Run All**:

| `MODE` | Điều kiện | Ghi chú |
|---|---|---|
| `"paper"` (mặc định) | 30 001 bước, tối đa 5 triệu Gaussian, 6 camera | Cần từ 2 phiên Kaggle 12 giờ trở lên (xem bước 4) |
| `"10k"` | 10 001 bước, tối đa 3 triệu Gaussian | Rẻ hơn ~3 lần; so `base` với `r13` công bằng nhưng không so trực tiếp với số của bài báo |

- Notebook tự dừng trước khi hết giờ phiên (giữ lại `POST_H` giờ để chạy bước đo). Checkpoint lưu mỗi 2000 bước. Nếu thiếu VRAM, giảm `CAP` (ví dụ `4_000_000`) và ghi rõ khi báo cáo.

**4. Chạy tiếp ở phiên sau (resume):**
- Mở lại notebook, chọn **Add Input → Notebook Output** của **mọi** phiên trước (vì mỗi output chỉ giữ checkpoint mới sinh ra trong phiên đó), rồi nhấn **Save & Run All**:
  - run đã xong sẽ được bỏ qua;
  - run đang dở sẽ tự động train tiếp từ checkpoint mới nhất;
  - các phần đo đã có kết quả sẽ không chạy lại.

**5. Đọc kết quả đầu ra trên Kaggle:**
- Toàn bộ kết quả được lưu trong `/kaggle/working/r13_084-paper/`:
  - `diag/<model>/`: sai số độ sâu mặt đường theo khoảng cách, PSNR/SSIM/LPIPS/FID;
  - `lane/<model>/summary.txt`: sai số độ sâu khi dịch làn 0 / ±3 m trên camera trái và phải;
  - `compare/compare.md`: bảng so sánh tổng hợp giữa `base` và `r13`;
  - `logs/`: log huấn luyện và `road_prior.npz` của `r13`.

> **Lưu ý khi dùng Kaggle:**
> - Nếu bạn chỉnh sửa mã trong `road_geometry/splatad_tools/` hoặc `lanecheck/`, chạy `python road_geometry/notebooks/build_r13_kaggle.py` để đồng bộ lại notebook (nếu lệch mã, unit test sẽ báo lỗi).
> - Môi trường Python 3.10 + CUDA 11.8 được cài trong `/tmp` nên sẽ cần cài lại ở mỗi phiên mới.
> - Hai notebook chẩn đoán [03](road_geometry/notebooks/03_splatad_depth_084_kaggle.ipynb) và [04](road_geometry/notebooks/04_splatad_ground_diag_084_kaggle.ipynb) chỉ đo trên checkpoint SplatAD có sẵn, không huấn luyện mô hình đề xuất.
> - Nhãn PandaSet dùng định dạng `pickle`, chỉ nên đọc/chạy `pandaset_tools.py stats` trong môi trường sandbox (Kaggle) thay vì máy cá nhân nếu chưa kiểm tra nguồn dữ liệu.

### C. Kiểm chứng mã nguồn trên CPU (máy cá nhân)

Không cần GPU để kiểm tra tính đúng đắn của các hàm lõi (bản đồ độ cao, `D*`, các hàm loss `D/G/W/V`, logic chọn Gaussian mặt đường, đồng bộ cờ giữa các script và cú pháp `.py`/`.sh`/`.ps1`):

```bash
pip install -r road_geometry/requirements-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
python road_geometry/tests/run_checks.py
```

---

## Thành phần mã nguồn chính (`road_geometry/splatad_tools/`)

| File | Chức năng |
|---|---|
| `splatad_e2.py` | Vá `SplatADModel` / `SplatADPipeline` khi train để gắn 5 thành phần ràng buộc (`D, I, G, W, V`) và xuất `road_prior.npz` |
| `ground_probe.py` | Dựng bản đồ độ cao lidar, tính `D*`, đếm Gaussian dưới đất và chẩn đoán độ sâu mặt đường |
| `road_masks.py` | Sinh mask đường bằng SegFormer cho ảnh camera |
| `ground_report.py` | Tổng hợp sai số độ sâu theo khoảng cách, xuất video chẩn đoán và `verdict.md` |
| `render_depth.py`, `depth_report.py` | Render RGB/độ sâu (gồm cả góc nhìn dịch làn) và đối chiếu với lidar |
| `road_flatness.py` | Đo độ kín, lệch độ cao, độ gồ ghề và lệch pháp tuyến bề mặt render khi dịch làn |
| `nvs_check.py` | Đánh giá bổ sung: đối chiếu điểm lidar thật (Pandar64, PandarGT), PSNR/LPIPS theo vùng, trọng số tia sau mặt đường, lidar render |
| `render_eval.py`, `eval_regions.py` | Render tập ảnh đánh giá và tính PSNR, SSIM, LPIPS, FID |
| `e2_compare.py`, `e3_visuals.py` | Tổng hợp bảng so sánh và xuất hình minh hoạ, video |
| `pandaset_tools.py` | Tải và thống kê sequence PandaSet qua HTTP range |
