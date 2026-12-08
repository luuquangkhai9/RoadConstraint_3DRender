# Chế độ bài báo SplatAD trên server GPU riêng

Thay cho notebook 05 + 06 với `PAPER = True` trên Kaggle. Train mọi run trên server theo cùng một điều kiện, để so sánh công bằng. Không trộn với model đã train trên Kaggle.

**Điều kiện train (như bài báo SplatAD):**
- 30001 bước;
- MCMC tối đa 5 triệu Gaussian;
- 6 camera;
- lịch độ phân giải và learning rate mặc định của code gốc;
- cùng commit neurad-studio / splatad mà Kaggle đã dùng.

| Run | Nội dung |
|---|---|
| `base` | SplatAD gốc train lại (qua `splatad_e2.py`, mọi thay đổi tắt) |
| `e2` | Loss độ sâu mặt đường D\*, bỏ init dưới đất, không phạt độ đục mặt đường |
| `e3` | E2 + mặt đường hình học: điểm giả, Gaussian dẹt, pháp tuyến, neo mềm |
| `e3_nd` | Như `e3`, tắt loss độ sâu |
| `e2nf` | Ablation: `e2` + loss pháp tuyến + loss dẹt (không điểm giả, không neo), để xem phần nào của E3 thật sự cần |
| `r1` | Vòng cuối: `e2nf` nhưng vẫn phạt độ đục mọi nơi (bỏ thay đổi 3 của E2) |
| `r2` | Vòng cuối: `e2nf`, chỉ miễn phạt độ đục **trên ô đường** |
| `r2b` | Vòng cuối: `e2`, chỉ miễn phạt độ đục trên ô đường |
| `r3` | Vòng cuối: `r2` + MCMC dời/thêm Gaussian tới bước 25000 (gốc 15000) |
| `r4` | Vòng cuối: `base` + MCMC tới bước 25000 |
| `r5` | `e3` nhưng vẫn phạt độ đục mọi nơi (= `r1` + điểm giả + neo). Chỉ có trong `road_geometry/`, xem mục dưới |
| `<run>_s<seed>` | Run bất kỳ với seed khác (gốc: 42), vd. `base_s43`, `r2_s43` |

`--runs final` = `r1 r2 r2b r3 r4`. Lý do chọn: docs/03 mục 5.8.

**Server:** 3× RTX 6000 Ada 48 GB. Server dùng chung, nên **xem `nvidia-smi` trước** rồi chọn GPU rảnh bằng `--gpus` (mặc định 1 và 2, mỗi GPU 1 run). Đo thật: khoảng **1 giờ/run** trên GPU rảnh (103 phút khi dùng chung), render eval 18 phút/model, các phép đo khác vài phút/model. 5 run của vòng cuối trên 2 GPU: khoảng 3,5 giờ train và 1 giờ đo.

## Chạy r5 (server đã reset)

Bản mã chính ở `road_geometry/` (trước 12/2026 là `code_r1/`): `splatad_tools/` là bản đã train `r1` (từ 08/12/2026 đổi mặc định D\* theo viewmat, tái lập cách cũ bằng `--e2-dstar-pose c2w --e2-dstar-offset False --vc-seed -1`), `paper_run.py` chỉ thêm `r5`. Không đẩy bản Kaggle cũ `road_geometry/archive/splatad_tools_kaggle/`: bản đó có phần E4 nhưng thiếu `rs_warp.py`, train sẽ lỗi (script đẩy tự chặn).

1. Máy bạn:

```powershell
powershell -ExecutionPolicy Bypass -File road_geometry\server\push_to_server.ps1
```

2. Server, trong tmux. Xem GPU rảnh, rồi thay `1` bằng số GPU đó:

```bash
tmux new -s paper
nvidia-smi
GPU=1 bash ~/splatad_paper/server/setup_env.sh
python3 ~/splatad_paper/server/paper_run.py run --quick --gpus 1
python3 ~/splatad_paper/server/paper_run.py run --runs r5 --gpus 1
```

3. Máy bạn:

```powershell
python road_geometry\server\backup_server.py
```

Kết quả về `server_results/paper_084_r5/`, không đè `paper_084/` (10 model). Mask đường dùng lại đúng file cũ. Log phải có dòng `Ô đường để đo: ... (giống hệt các run cũ)`; nếu thấy `!! KHÁC sha256` thì phải đối chiếu `road_prior.npz` trước khi so r5 với run cũ. Server chỉ có r5 nên không có `compare.md`; bảng gộp làm ở máy từ `paper_084/diag` và `paper_084_r5/diag`.

## File

| File | Chạy ở | Việc |
|---|---|---|
| `push_to_server.ps1` | Máy bạn (PowerShell) | Đóng gói `splatad_tools/` + `server/`, gửi qua `ssh bcse-kit` (bạn gõ mật khẩu), giải nén vào `~/splatad_paper` |
| `setup_env.sh` | Server | Cài micromamba + 2 môi trường (không cần sudo), biên dịch và kiểm tra kernel SplatAD |
| `check_splatad.py` | Server (`setup_env.sh` gọi) | Kiểm tra kernel camera, import pandaset/zod, method `splatad` |
| `paper_run.py` | Server (`python3` hệ thống) | Tải dữ liệu 084 → mask đường → train các run → đo mặt đường → PSNR/SSIM/LPIPS/FID → lidar, phép đo bổ sung → `compare.md` → hình + video |
| `pull_from_server.ps1` | Máy bạn (PowerShell) | Kéo kết quả (không kèm checkpoint) về `server_results\`; `-Checkpoints`, `-ClipsRaw` lấy thêm checkpoint, ảnh render từng frame |
| `backup_server.py` | Máy bạn | **Sao lưu toàn bộ** trước khi server reset: kéo phần còn thiếu, đối chiếu sha256 từng file (gửi kèm `backup_remote.py`, `backup_ckpt.py` sang server) |
| `backup_ckpt.py` | Server (`pull_from_server.ps1 -Checkpoints` gọi) | Chép checkpoint cuối của từng model, chỉ giữ trọng số (bỏ optimizer), vào `work/<...>/ckpt_backup/` |

Host `bcse-kit` có `RequestTTY force` + `RemoteCommand`, nên **scp/sftp không dùng được**. Hai script `.ps1` truyền file dạng base64 qua chính phiên ssh, có kiểm tra sha256.

## Các bước

**1. Đẩy code lên** (máy bạn, PowerShell, ở thư mục dự án):

```powershell
powershell -ExecutionPolicy Bypass -File road_geometry\server\push_to_server.ps1
```

Gõ mật khẩu khi được hỏi, rồi chờ đến khi hiện `PUSH_OK`. Nếu không thấy `PUSH_OK`, dùng cách dự phòng:
- thêm `-Clipboard` vào lệnh trên;
- `ssh bcse-kit`;
- dán vào cửa sổ ssh (chuột phải).

Sửa script nào ở máy thì chạy lại lệnh đẩy (ghi đè, không đụng dữ liệu hay kết quả trên server).

**2. Cài môi trường** (trên server, trong tmux để không mất khi rớt mạng):

```bash
tmux new -s paper            # lần sau: tmux attach -t paper
bash ~/splatad_paper/server/setup_env.sh
```

Lần đầu mất khoảng 30–45 phút. Chạy lại an toàn: bước nào xong thì bỏ qua. Cuối cùng phải thấy `==> TẤT CẢ OK, train được` (từ `check_splatad.py`) và `XONG`. Có `[LỖI]` thì script dừng ở đó.

**3. Chạy thử** (khoảng 30–60 phút, gồm tải dữ liệu khoảng 2 GB):

```bash
python3 ~/splatad_paper/server/paper_run.py run --quick
```

Lần này chạy `base` + `e3` với 1001 bước. Độ phân giải đầy đủ từ bước 200, nên lộ sớm lỗi hết VRAM do độ phân giải. 1001 bước **không** đủ để chạm trần 5 triệu Gaussian, nên VRAM cao nhất phải xem ở lần chạy thật. Kết quả nằm ở `~/splatad_paper/work/paper_084_quick/`. Cần xem:
- `logs/paper_run.log` không có `LỖI`;
- `logs/train_e3.log` không có `out of memory`;
- tốc độ train (giây/bước) ở cuối `logs/train_*.log`.

**4. Chạy thật:**

```bash
python3 ~/splatad_paper/server/paper_run.py run
```

- Thoát tmux mà vẫn để chạy: `Ctrl+B`, rồi `D`.
- Xem tiến độ: `python3 ~/splatad_paper/server/paper_run.py status`.
- Bị ngắt (rớt mạng, server khởi động lại, Ctrl+C): chạy lại đúng lệnh trên. Run đã xong được bỏ qua, run dở train tiếp từ checkpoint mới nhất (lưu mỗi 2000 bước).

**4b. Vòng cuối** (sau khi đẩy code mới; không cần cài lại môi trường):

```bash
# phép đo bổ sung cho model đã có, không train (khoảng 30-40 phút trên 2 GPU)
python3 ~/splatad_paper/server/paper_run.py run --runs base e2 e2nf e3 e3_nd --steps lidar nvs
# chạy thử code mới (1001 bước)
python3 ~/splatad_paper/server/paper_run.py run --quick --runs r2 r3 --steps train
# train 5 run + mọi phép đo (bảng gồm cả model cũ)
python3 ~/splatad_paper/server/paper_run.py run --runs final --steps train probe eval lidar nvs compare flat
```

Trong `logs/train_r2.log` phải có dòng `[E2] bước ...: miễn phạt độ đục N / M Gaussian`; cuối train N của r2 nên dưới khoảng 2 triệu (khi miễn phạt mọi ô, e2 và e3 có 3,4 triệu).

**5. Kéo kết quả về** (máy bạn):

```powershell
powershell -ExecutionPolicy Bypass -File road_geometry\server\pull_from_server.ps1
```

Thêm `-NoVideo` nếu chỉ cần bảng và hình, `-ClipsOnly` để chỉ lấy `clips/`. Thêm `-Work paper_084_quick` để lấy kết quả chạy thử.

## Tuỳ chọn `paper_run.py run`

| Tuỳ chọn | Mặc định | Ghi chú |
|---|---|---|
| `--gpus 1 2` | 1 2 | GPU nào rảnh thì chọn GPU đó. Script cảnh báo nếu GPU đang có tiến trình khác dùng trên 2 GB |
| `--per-gpu 2` | 1 | 2 run cùng lúc trên 1 GPU 48 GB (nhanh hơn tổng thể nếu VRAM đủ; xem VRAM ở lần chạy thử) |
| `--runs final` | mọi run | Chỉ **train** một số run (nhận cả nhóm `final` và `<run>_s<seed>`). Phần đo và bảng luôn gồm mọi run đã train xong |
| `--cap 4000000` | 5000000 | Hết VRAM thì giảm, và ghi rõ khi báo cáo (lệch điều kiện bài báo) |
| `--steps probe eval lidar nvs compare flat visuals clips` | mọi bước | Chạy lại riêng phần đo, hình hoặc clip. Chỉ làm clip: `--steps clips`; chỉ đo độ phẳng: `--steps flat` |
| `--clip-models base e2 e3` | base e2 e3 | Model làm clip |
| `--no-eval` | | Bỏ render eval PSNR/SSIM/LPIPS/FID (khoảng 18 phút/model) và eval lidar |
| `--dry-run` | | Chỉ in lệnh |

## Kết quả (`~/splatad_paper/work/paper_084/`)

| Thư mục | Nội dung |
|---|---|
| `compare/compare.md` | Bảng so sánh gốc / E2 / E3 / E3_nd (mặt đường theo khoảng cách, PSNR/SSIM/LPIPS/FID) + kết luận theo tiêu chí thành công |
| `compare/flatness.md` | Mặt đường có **kín, phẳng** khi dịch làn 0–3 m không (`road_flatness.py`): tỉ lệ thủng, độ cao bề mặt render lệch mặt đất thật, lồi lõm giữa pixel kề nhau, lệch pháp tuyến. Ảnh: `diag/<model>/flat/preview_<camera>.png` |
| `compare/nvs_check.md` | Phép đo bổ sung (`nvs_check.py`): độ sâu so với điểm lidar eval thật và PandarGT, PSNR/LPIPS/SSIM theo vùng, trọng số sau mặt đường, PSNR mặt đường khi dịch làn so với ảnh thật warp, chỉ số lidar do model render |
| `visuals/` | Hình 02–07 như notebook 06 + `summary.md`, video gốc \| E2 \| E3 (dịch làn 0/1/2 m) |
| `clips/` | 18 clip = 3 model (base, e2, e3) × 6 camera, mọi frame. Mỗi clip 2×2: ảnh thật \| ảnh thật + mask đường / render + PSNR vùng đường \| độ sâu render + sai số độ sâu vùng đường (đỏ = pixel sai >15%). `README.md` (bảng trung bình trên frame eval), `per_frame_metrics.csv` |
| `diag/<run>/` | `ground_report.py` (`summary.csv`, `verdict.md`, video 6 ô) + `metrics.json` |
| `01_segment_map/` | Ảnh gốc \| segment map \| mask đường |
| `logs/` | `paper_run.log`, log từng bước, `e2_log.jsonl` (loss theo bước), `road_prior.npz` của e3 |
| `splatad_outputs/` | Checkpoint (không kéo về) |
| `run_config.json` | Điều kiện train + commit code, để ghi vào báo cáo |

## Sao lưu trước khi server reset

**Dùng một lệnh này** (máy bạn, PowerShell, ở thư mục dự án; không cần đẩy code trước). Gõ mật khẩu 1 lần:

```powershell
python road_geometry\server\backup_server.py
```

Xong khi dòng cuối là `ĐỦ: N/N file khớp sha256`. Hiện `CHƯA ĐỦ`, `KHÔNG ĐỦ` hoặc có dòng `!!` thì **chưa an toàn để reset**: xử lý rồi chạy lại đúng lệnh (chỉ gửi phần còn thiếu).

| Gồm | Không gồm (chương trình in rõ dung lượng từng nhóm) |
|---|---|
| Mọi file trong `work/*`: `compare`, `diag`, `visuals`, `clips` (cả video), `logs`, TensorBoard, config, mask, `run_config.json`, cả `paper_084_quick` | `envs`, `mamba`, `bin` (`setup_env.sh` cài lại), `src` (clone lại; `git diff` đã lưu) |
| Checkpoint cuối của **mọi run tìm thấy** (kể cả `s0`–`s4`, `<run>_s<seed>`), bỏ optimizer, khoảng 550 MB/model | Checkpoint đủ optimizer (`--include fullckpt`, 1,6 GB/model, chỉ cần để train tiếp) |
| Mã trên server, `pip freeze`, commit + `git diff` mã gốc, `nvidia-smi`, danh sách thư mục home | Dữ liệu PandaSet (`--include data`, hoặc tải lại) |
| Mọi file lạ khác dưới `~/splatad_paper` | Ảnh trung gian `raw`, `vis_raw` (`--include raw`), `clips_raw` (`--include clips_raw`), `eval_tmp`: render lại được từ checkpoint |

- Kết quả: `server_results\<work>\`; phần ngoài `work/`: `server_results\_server\`. File ở máy khác nội dung với server được giữ ở `server_results\_old\<thời điểm>\` trước khi ghi đè.
- `python road_geometry\server\backup_server.py --check`: chỉ xem còn thiếu gì.
- Chỉ kéo thứ nằm dưới `~/splatad_paper`. File bạn để ở chỗ khác trên server thì xem `server_results\_server\meta\home_ls.txt` và tự sao lưu.
- Checkpoint gọn **đủ để render, đo, làm clip**, không đủ để train tiếp.
- Mã nguồn chỉ là bản sao của thư mục dự án trên máy bạn; hãy sao lưu chính thư mục dự án.

Kéo một phần, không đối chiếu: `pull_from_server.ps1` (kết quả, không checkpoint), `-ClipsOnly`, `-Checkpoints -Runs "base e3"`, `-NoVideo`, `-ClipsRaw -Runs base`. Danh sách `-Runs` phải tự kê. `clips_raw/<model>/<camera>/`: `rgb_s0/NNN.png` (render RGB, nửa độ phân giải), `depth/NNN.npy` (độ sâu float16, m), `frames.json`; riêng `base` có thêm `gt/NNN.png` và `common/NNN.npz` (D\*, mask đường, điểm lidar chiếu).

## Đo lại với độ sâu trung vị (base, r1)

Checkpoint base/r1 chỉ còn ở máy (`server_results\paper_084\ckpt_backup\`). Đẩy lên rồi đo `road_flatness.py --median`
(cùng pixel, cùng ô đường, ra cả ED lẫn trung vị):

1. `powershell -ExecutionPolicy Bypass -File road_geometry\server\push_to_server.ps1`
2. `powershell -ExecutionPolicy Bypass -File road_geometry\server\push_ckpt.ps1` (mặc định `-Runs base,r1`; ~1,5 GB base64, kiểm tra sha256 từng file)
3. Trên server, trong tmux: `nvidia-smi`, rồi `python3 ~/splatad_paper/server/median_flat.py --gpus <2 GPU rảnh>`
4. `powershell -ExecutionPolicy Bypass -File road_geometry\server\pull_from_server.ps1 -Work median_084`
   -> `server_results\median_084\compare\flatness_median.md`, mục "ED và độ sâu trung vị".
