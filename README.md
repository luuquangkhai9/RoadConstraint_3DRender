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
  tests/                      Kiểm chứng không cần GPU: unit test CPU + run_checks.py
  requirements-cpu.txt        Thư viện để kiểm chứng mã, dựng bảng ở máy cá nhân (CPU)
  notebooks/                  Kaggle: 05 train + đo r13 (sinh bằng build_r13_kaggle.py), 03 độ sâu, 04 chẩn đoán mặt đất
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

Có hai cách chạy, tuỳ hạ tầng:
- **A. Chỉ có Kaggle:** không có GPU riêng, dùng GPU miễn phí của Kaggle.
- **B. Có server GPU riêng.**

Ở cả hai cách, máy cá nhân chỉ cần CPU để kiểm chứng mã và đọc kết quả (mục C). Mọi lệnh ở máy cá nhân chạy từ **thư mục gốc repo**. Kết quả đã train (`server_results/`, khoảng 10 GB) không nằm trên git.

### A. Chỉ có Kaggle (không có GPU riêng)

Dùng notebook [05_splatad_r13_084_kaggle.ipynb](road_geometry/notebooks/05_splatad_r13_084_kaggle.ipynb). Notebook train và đo hai mô hình trên 2 GPU T4: `base` (SplatAD gốc) và `r13` (đề xuất).

Notebook tự chứa mọi thứ cần thiết:
- mã `splatad_tools/`, `lane_depth_check.py`, `check_splatad.py`;
- mask đường `assets/road_masks_084.npz`;
- cờ r13 lấy từ `lanecheck/train.sh`.

Tất cả được nhúng nguyên văn bằng [build_r13_kaggle.py](road_geometry/notebooks/build_r13_kaggle.py). Notebook không cần SSH hay tải mã từ GitHub.

**1. Mở notebook trên Kaggle:**
- *Create → New Notebook → File → Import Notebook*, chọn file `.ipynb` ở trên.
- *Settings*: Accelerator **GPU T4 x2**, Internet **On**.

**2. Chạy thử.** Để `QUICK_TEST = True` (mặc định), rồi *Run All*:
- 1001 bước, chỉ `r13`, đo 2 frame;
- cài môi trường mất 30–45 phút, sau đó train khoảng 30–40 phút;
- mục đích là bắt lỗi và kiểm VRAM ở 5 triệu Gaussian.

Cần thấy:
- `==> TẤT CẢ OK, train được`;
- các dòng `[E3] bước …` và `[VC] bước …`;
- không có `out of memory`.

**3. Chạy thật.** Đổi `QUICK_TEST = False`, chọn `MODE`, rồi *Save Version → Save & Run All*:

| `MODE` | Điều kiện | Ghi chú |
|---|---|---|
| `"paper"` (mặc định) | 30001 bước, tối đa 5 triệu Gaussian, 6 camera, như số trong báo cáo | Không xong trong một phiên 12 giờ: cần 2 phiên trở lên (bước 4) |
| `"10k"` | 10001 bước, tối đa 3 triệu Gaussian | Rẻ hơn khoảng 3 lần. So base với r13 công bằng, nhưng không đặt cạnh số của báo cáo |

Train tự dừng trước hạn phiên, giữ lại `POST_H` giờ để đo. Checkpoint được lưu mỗi 2000 bước. Hết VRAM thì giảm `CAP` (ví dụ 4 000 000) và ghi rõ khi báo cáo.

**4. Chạy tiếp ở phiên sau.** Mở lại notebook, *Add Input* → *Notebook Output* của phiên trước, rồi *Save & Run All* lần nữa:
- run đã xong thì bỏ qua;
- run dở train tiếp từ checkpoint mới nhất;
- phần đo đã có thì không làm lại.

**5. Đọc kết quả.** Kết quả nằm trong `/kaggle/working/r13_084-paper/`:

| Thư mục | Nội dung |
|---|---|
| `diag/<model>/` | Độ sâu mặt đường theo khoảng cách ở tư thế camera thật, PSNR/SSIM/LPIPS/FID |
| `lane/<model>/summary.txt` | Độ sâu khi dịch làn 0 / ±3 m, camera trái và phải |
| `compare/compare.md` | Bảng so sánh base với r13 |
| `logs/` | Log train, `road_prior.npz` của r13 |

Tải output về (*Output → Download*) và giải nén vào `server_results/kaggle_084/` để đọc ở máy.

**Lưu ý:**
- Thời gian ở trên là ước tính từ các lần chạy E2/E3 trước trên Kaggle. Notebook 05 **chưa được chạy thử trên Kaggle**; em mới kiểm cú pháp từng ô và giả lập luồng chạy ở máy.
- Sửa mã trong repo thì sinh lại notebook: `python road_geometry/notebooks/build_r13_kaggle.py`. Nếu notebook lệch mã, unit test sẽ báo lỗi.
- Notebook [03](road_geometry/notebooks/03_splatad_depth_084_kaggle.ipynb) và [04](road_geometry/notebooks/04_splatad_ground_diag_084_kaggle.ipynb) chỉ đo trên checkpoint SplatAD 084 có sẵn, không train phương pháp đề xuất.

### B. Có server GPU riêng (Linux, GPU NVIDIA)

Đã dùng 3× RTX 6000 Ada 48 GB. Yêu cầu:
- Linux, driver NVIDIA, gcc ≤ 11 hoặc có `g++-11`;
- không cần sudo.

Mọi thứ đặt trong `~/splatad_paper/`. Hướng dẫn đủ bước và tuỳ chọn ở [road_geometry/server/README.md](road_geometry/server/README.md).

**1. Đưa mã lên máy GPU.**

Server `bcse-kit` không dùng được scp. Từ máy cá nhân, chạy hai script sau (PowerShell, tự gõ mật khẩu SSH):

```powershell
powershell -ExecutionPolicy Bypass -File road_geometry\server\push_to_server.ps1
powershell -ExecutionPolicy Bypass -File road_geometry\lanecheck\lanecheck.ps1
```

Script đầu gửi `splatad_tools/`, `server/` và `assets/`. Script sau gửi mã đo vào `~/splatad_paper/lanecheck`.

Máy GPU khác: clone repo ngay trên máy đó rồi chép vào đúng bố cục.

```bash
mkdir -p ~/splatad_paper/lanecheck
cp -r road_geometry/splatad_tools road_geometry/server road_geometry/assets ~/splatad_paper/
cp road_geometry/splatad_tools/*.py road_geometry/lanecheck/*.py road_geometry/lanecheck/*.sh ~/splatad_paper/lanecheck/
```

**2. Cài môi trường** (trong tmux). Cài micromamba, neurad-studio và SplatAD đúng commit đã dùng, biên dịch kernel; lần đầu mất 30–45 phút:

```bash
bash ~/splatad_paper/server/setup_env.sh
```

**3. Huấn luyện và đo.** `paper_run.py` lo toàn bộ quy trình:
- tải dữ liệu, tạo mask;
- huấn luyện;
- đo mặt đường, PSNR/SSIM/LPIPS/FID, lidar;
- bảng so sánh, hình và video.

Kết quả nằm ở `~/splatad_paper/work/paper_084_r13/`. Chạy lại đúng lệnh thì bước đã xong được bỏ qua, run đang dở thì train tiếp.

```bash
python3 ~/splatad_paper/server/paper_run.py run --quick         # chạy thử 1001 bước (30–60 phút)
python3 ~/splatad_paper/server/paper_run.py run                 # base + r13
python3 ~/splatad_paper/server/paper_run.py run --runs all      # base, r1, r13
```

Mỗi run mất khoảng 1 giờ trên GPU rảnh (108 phút cho mô hình đề xuất khi GPU dùng chung). GPU ít VRAM hơn thì thêm `--cap 4000000` và ghi rõ khi báo cáo.

**4. Đo độ sâu khi dịch làn và chẩn đoán** (trong `~/splatad_paper/lanecheck`).

`train.sh` train riêng r13 vào cùng thư mục và cùng tên thí nghiệm với `paper_run.py`, nên hai cách dùng chung checkpoint. Các lệnh đo cần ô đường mà lần train r13 ghi ra:

```bash
bash ~/splatad_paper/lanecheck/train.sh r13     # bỏ qua nếu đã train r13 bằng paper_run.py
cp ~/splatad_paper/work/paper_084_r13/logs/r13/road_prior.npz ~/splatad_paper/lanecheck/
bash ~/splatad_paper/lanecheck/lc.sh all        # độ sâu khi dịch làn: base, r1, r13
bash ~/splatad_paper/lanecheck/lc.sh c          # tâm hạt trung bình trên tia
bash ~/splatad_paper/lanecheck/lc.sh fig        # bộ ảnh báo cáo
```

**5. Kéo kết quả về máy cá nhân.** Mặc định không kèm checkpoint; thêm `-Checkpoints` để lấy checkpoint gọn. Sau đó dựng bảng theo mục C.

```powershell
powershell -ExecutionPolicy Bypass -File road_geometry\server\pull_from_server.ps1
powershell -ExecutionPolicy Bypass -File road_geometry\lanecheck\lanecheck.ps1 -Pull
```

### C. Máy cá nhân (CPU): kiểm chứng mã, dựng lại bảng

**1. Cài thư viện** (Python 3.10+):

```powershell
pip install -r road_geometry/requirements-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

**2. Kiểm chứng mã.** Lệnh này mất khoảng 15 giây và chạy 24 unit test trên cảnh tổng hợp có đáp số giải tích. Test phủ:
- bản đồ độ cao, D\*, pose viewmat;
- các loss D, G, W, V;
- chọn Gaussian mặt đường, bỏ phiếu ô đường;
- lịch λ và việc dừng khi camera ảo lỗi;
- cờ r13 phải giống nhau giữa `train.sh`, `paper_run.py`, README và notebook Kaggle;
- notebook 05 phải khớp mã hiện tại.

Lệnh còn kiểm cú pháp mọi file `.py`, `.sh` (`bash -n`, kèm kiểm LF) và `.ps1`.

```powershell
python road_geometry/tests/run_checks.py
```

Chỉ chạy unit test: `python -m unittest discover -s road_geometry/tests -v`. Phần train và render cần GPU nên không có trong test.

**3. Dựng lại bảng và hình của báo cáo** (cần `server_results/`):

```powershell
python road_geometry/tests/run_checks.py --report
python road_geometry/lanecheck/cmp_local.py r13
```

- `--report` chạy các script trong `road_geometry/docs/phan_tich_03/`, ra số và hình (`server_results/paper_figs/`).
- `cmp_local.py` dựng `compare.md`, `flatness.md`, `nvs_check.md` cho base, r1, r13.
- Thống kê Gaussian đọc thẳng từ checkpoint, chạy trên CPU:

  `python road_geometry/lanecheck/gauss_strips.py --prior <road_prior.npz> --model r13=<step-*.ckpt>`

### Cờ và tái lập

Cờ của từng thành phần, theo `lanecheck/train.sh` (siêu tham số đầy đủ ở Phụ lục A của báo cáo):

| Thành phần | Cờ của `splatad_e2.py` |
|---|---|
| D + I | `--e2-depth-loss True --e2-drop-ug-init True` |
| G | `--e3-flat 0.1 --e3-normal 0.1 --e3-band 0.3 --e3-floor 0.003` |
| W | `--e3-extent 0.1 --e3-extent-max 0.10` |
| V | `--vc 0.1 --vc-min 0.5 --vc-max 2.0 --vc-margin 0.05 --vc-down 4 --vc-every 1` |

Lưu ý:
- `--vc-margin 0.05` là ngưỡng một phía 1,05·D\*, không phải lề ảnh.
- Mặc định của mã tính D\* theo đúng camera gsplat đã render (`--e2-dstar-pose viewmat`), trên bản đồ đã nâng cho khớp lidar mặt đường (`--e2-dstar-offset True`), và lấy độ dịch camera ảo từ RNG riêng (`--vc-seed 0`).
- Checkpoint r1, r13 trong báo cáo được train trước ba thay đổi này. Muốn tái lập đúng hành vi cũ thì thêm `--e2-dstar-pose c2w --e2-dstar-offset False --vc-seed -1`.
- Mới đo ảnh hưởng của việc đổi pose: đo lại cùng checkpoint theo hai cách lấy pose, Bad₁₅ lệch ≤ 0,4 điểm (báo cáo, Phụ lục B). Ảnh hưởng của bản đồ nâng và RNG riêng chưa đo, vì phải train lại mới biết.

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
- Môi trường Python 3.10 + CUDA 11.8 được tạo trong `/tmp`, nên phải cài lại mỗi phiên (khoảng 30–45 phút với notebook 05, vì build gsplat/splatad từ mã nguồn; ước tính, chưa đo).
- Checkpoint được lưu vào `/kaggle/working` mỗi 2000 bước. Muốn chạy tiếp: thêm output cũ làm Input (notebook 05 tự tìm; notebook 03/04 điền `RESUME_FROM`).
- Nhãn PandaSet là file pickle, có thể chạy mã tuỳ ý khi đọc. Nên chạy `pandaset_tools.py stats` trên Kaggle, không chạy trên máy cá nhân.
