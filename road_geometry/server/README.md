# Chế độ bài báo SplatAD trên server GPU riêng

Train mọi run trên server theo cùng một điều kiện, để so sánh công bằng. Không trộn với model đã train trên Kaggle.

**Điều kiện train (như bài báo SplatAD):**
- 30001 bước;
- MCMC tối đa 5 triệu Gaussian;
- 6 camera;
- lịch độ phân giải và learning rate mặc định của code gốc;
- cùng commit neurad-studio / splatad mà Kaggle đã dùng.

| Run | Nội dung |
|---|---|
| `base` | SplatAD gốc train lại (qua `splatad_e2.py`, mọi thay đổi tắt) |
| `r16` | **Phương pháp đề xuất**: cùng thành phần với `r13` (loss độ sâu D\*, bỏ init dưới đất, loss dẹt + pháp tuyến, loss độ rộng Gaussian, camera ảo một phía), train bằng mặc định hiện tại của mã |
| `r15` | Ablation: `r16` bỏ camera ảo |
| `r1` | Ablation: `r16` bỏ loss độ rộng và camera ảo |
| `<run>_s<seed>` | Run bất kỳ với seed khác (gốc: 42), vd. `base_s43`, `r16_s43` |

Mặc định `run` train `base` + `r16`; `--runs all` = `base r1 r15 r16`. Checkpoint `r13` gốc được train bằng [`lanecheck/train.sh`](../lanecheck/train.sh); `bash train.sh r13` tái lập đúng hành vi mã lúc đó (`--e2-dstar-pose c2w --e2-dstar-offset False --vc-seed -1`). Các biến thể cũ (`e2`, `e3`, `e3_nd`, `e2nf`, `r2`–`r5`: điểm giả, neo mềm, miễn phạt độ đục, MCMC dài hơn) đã gỡ khỏi mã; kết quả của chúng vẫn ở `server_results/paper_084*/` và docs/03.

Kết quả ghi vào `~/splatad_paper/work/paper_084_r13/`, không đè các thư mục `paper_084*` cũ. Mask đường dùng lại đúng file đã dùng cho `r1`, `r13` (`assets/road_masks_084.npz`, kiểm tra sha256).

**Server:** 3× RTX 6000 Ada 48 GB. Server dùng chung, nên **xem `nvidia-smi` trước** rồi chọn GPU rảnh bằng `--gpus` (mặc định 1 và 2, mỗi GPU 1 run). Đo thật: khoảng **1 giờ/run** trên GPU rảnh (103 phút khi dùng chung), render eval 18 phút/model, các phép đo khác vài phút/model.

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

Lần này chạy `base` + `r16` với 1001 bước. Độ phân giải đầy đủ từ bước 200, nên lộ sớm lỗi hết VRAM do độ phân giải. 1001 bước **không** đủ để chạm trần 5 triệu Gaussian, nên VRAM cao nhất phải xem ở lần chạy thật. Kết quả nằm ở `~/splatad_paper/work/paper_084_r13_quick/`. Cần xem:
- `logs/paper_run.log` không có `LỖI`;
- `logs/train_r16.log` không có `out of memory`;
- tốc độ train (giây/bước) ở cuối `logs/train_*.log`.

**4. Chạy thật:**

```bash
python3 ~/splatad_paper/server/paper_run.py run
```

- Thoát tmux mà vẫn để chạy: `Ctrl+B`, rồi `D`.
- Xem tiến độ: `python3 ~/splatad_paper/server/paper_run.py status`.
- Bị ngắt (rớt mạng, server khởi động lại, Ctrl+C): chạy lại đúng lệnh trên. Run đã xong được bỏ qua, run dở train tiếp từ checkpoint mới nhất (lưu mỗi 2000 bước).

**4b. Đủ ablation** (sau khi `base` + `r16` xong; không cần cài lại môi trường):

```bash
python3 ~/splatad_paper/server/paper_run.py run --runs all
```

Run đã xong được bỏ qua, nên lệnh này chỉ train thêm `r1`, `r15` rồi đo lại bảng cho cả 4 run. Trong `logs/train_r16.log` phải có dòng `[E3] bước ...` kèm `trục lớn (dải + dưới đất, N hạt)` và dòng `[VC] bước ...: N camera ảo`; `train_r15.log` có `[E3]` nhưng không có `[VC]`.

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
| `--runs all` | base r16 | Chỉ **train** một số run (nhận cả nhóm `all` và `<run>_s<seed>`). Phần đo và bảng luôn gồm mọi run đã train xong |
| `--cap 4000000` | 5000000 | Hết VRAM thì giảm, và ghi rõ khi báo cáo (lệch điều kiện bài báo) |
| `--steps probe eval lidar nvs compare flat visuals clips` | mọi bước | Chạy lại riêng phần đo, hình hoặc clip. Chỉ làm clip: `--steps clips`; chỉ đo độ phẳng: `--steps flat` |
| `--clip-models base r1 r16` | base r16 | Model làm clip |
| `--no-eval` | | Bỏ render eval PSNR/SSIM/LPIPS/FID (khoảng 18 phút/model) và eval lidar |
| `--dry-run` | | Chỉ in lệnh |

## Kết quả (`~/splatad_paper/work/paper_084_r13/`)

| Thư mục | Nội dung |
|---|---|
| `compare/compare.md` | Bảng so sánh các run (mặt đường theo khoảng cách, PSNR/SSIM/LPIPS/FID) + kết luận theo tiêu chí thành công |
| `compare/flatness.md` | Mặt đường có **kín, phẳng** khi dịch làn 0–3 m không (`road_flatness.py`): tỉ lệ thủng, độ cao bề mặt render lệch mặt đất thật, lồi lõm giữa pixel kề nhau, lệch pháp tuyến. Ảnh: `diag/<model>/flat/preview_<camera>.png` |
| `compare/nvs_check.md` | Phép đo bổ sung (`nvs_check.py`): độ sâu so với điểm lidar eval thật và PandarGT, PSNR/LPIPS/SSIM theo vùng, trọng số sau mặt đường, PSNR mặt đường khi dịch làn so với ảnh thật warp, chỉ số lidar do model render |
| `visuals/` | Hình 02–07 (`e3_visuals.py`) + `summary.md`, video gốc \| r1 \| r16 (dịch làn 0/1/2 m) |
| `clips/` | 12 clip = 2 model (base, r16) × 6 camera, mọi frame. Mỗi clip 2×2: ảnh thật \| ảnh thật + mask đường / render + PSNR vùng đường \| độ sâu render + sai số độ sâu vùng đường (đỏ = pixel sai >15%). `README.md` (bảng trung bình trên frame eval), `per_frame_metrics.csv` |
| `diag/<run>/` | `ground_report.py` (`summary.csv`, `verdict.md`, video 6 ô) + `metrics.json` |
| `01_segment_map/` | Ảnh gốc \| segment map \| mask đường |
| `logs/` | `paper_run.log`, log từng bước, `e2_log.jsonl` (loss theo bước), `road_prior.npz` của từng run |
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
| Mọi file trong `work/*`: `compare`, `diag`, `visuals`, `clips` (cả video), `logs`, TensorBoard, config, mask, `run_config.json`, cả `*_quick` | `envs`, `mamba`, `bin` (`setup_env.sh` cài lại), `src` (clone lại; `git diff` đã lưu) |
| Checkpoint cuối của **mọi run tìm thấy** (kể cả `s0`–`s4`, `<run>_s<seed>`), bỏ optimizer, khoảng 550 MB/model | Checkpoint đủ optimizer (`--include fullckpt`, 1,6 GB/model, chỉ cần để train tiếp) |
| Mã trên server, `pip freeze`, commit + `git diff` mã gốc, `nvidia-smi`, danh sách thư mục home | Dữ liệu PandaSet (`--include data`, hoặc tải lại) |
| Mọi file lạ khác dưới `~/splatad_paper` | Ảnh trung gian `raw`, `vis_raw` (`--include raw`), `clips_raw` (`--include clips_raw`), `eval_tmp`: render lại được từ checkpoint |

- Kết quả: `server_results\<work>\`; phần ngoài `work/`: `server_results\_server\`. File ở máy khác nội dung với server được giữ ở `server_results\_old\<thời điểm>\` trước khi ghi đè.
- `python road_geometry\server\backup_server.py --check`: chỉ xem còn thiếu gì.
- Chỉ kéo thứ nằm dưới `~/splatad_paper`. File bạn để ở chỗ khác trên server thì xem `server_results\_server\meta\home_ls.txt` và tự sao lưu.
- Checkpoint gọn **đủ để render, đo, làm clip**, không đủ để train tiếp.
- Mã nguồn chỉ là bản sao của thư mục dự án trên máy bạn; hãy sao lưu chính thư mục dự án.

Kéo một phần, không đối chiếu: `pull_from_server.ps1` (kết quả, không checkpoint), `-ClipsOnly`, `-Checkpoints -Runs "base r16"`, `-NoVideo`, `-ClipsRaw -Runs base`. Danh sách `-Runs` phải tự kê. `clips_raw/<model>/<camera>/`: `rgb_s0/NNN.png` (render RGB, nửa độ phân giải), `depth/NNN.npy` (độ sâu float16, m), `frames.json`; riêng `base` có thêm `gt/NNN.png` và `common/NNN.npz` (D\*, mask đường, điểm lidar chiếu).

