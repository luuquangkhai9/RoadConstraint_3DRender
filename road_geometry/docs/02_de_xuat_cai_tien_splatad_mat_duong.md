# Đề xuất cải tiến SplatAD: hình học mặt đường vùng gần xe

## 0. Bài toán

**Hiện tượng.** SplatAD render ảnh RGB đúng, nhưng bản đồ độ sâu của mặt đường gần camera lại sai nặng. Ở đó xuất hiện các mảng sáng (độ sâu 100–200 m tại chỗ thật chỉ 3–8 m) và các vệt dài tỏa về điểm tụ. Lỗi tập trung ở vùng lidar không quét tới hoặc chỉ quét thưa.

**Số liệu đo được** (scene 084, `right_camera`, 80 frame, trên các điểm lidar mặt đường):

| Khoảng cách | ED đúng (≤15%) | Mặt đường trong suốt | ED bị kéo | medRel ED | medRel độ sâu trung vị |
|---|---|---|---|---|---|
| 0–10 m | 16% | 13% | 70% | 2,57 | ~0,02 |
| 10–20 m | 41% | 10% | 46% | 0,25 | ~0,02 |
| 20–80 m | ~60% | ~0% | ~37% | ~0,1 | ~0,02 |

Ngay cả ở nơi có lidar, mặt đường gần xe đã sai nhiều trên bản đồ ED. Ở vùng mù, hiện chưa có ground truth để đo, và ảnh mẫu của bài toán cho thấy lỗi còn nặng hơn.

### Nguyên nhân, đối chiếu với code `nerfstudio/models/splatad.py`

| # | Nguyên nhân | Bằng chứng trong code / dữ liệu |
|---|---|---|
| A | **Vùng gần xe không có giám sát độ sâu.** Loss lidar chỉ tác dụng dọc tia lidar; vùng mù và khoảng giữa các vòng quét thưa không bị ràng buộc | `get_loss_dict`: depth/line-of-sight loss chỉ có khi `"raster_pts" in batch`; batch camera chỉ có L1 + SSIM |
| B | **Mơ hồ hình học.** Nhựa đường đều màu, xe chạy tiến thẳng, nên loss ảnh không phân biệt Gaussian ở mặt đường với Gaussian ở xa hơn trên cùng tia. Decoder CNN (`rgb_decoder`, kernel 3) và màu nền `(1-alpha)*background` còn bù được màu khi lớp Gaussian bên dưới mỏng | dòng 1020–1024 |
| B' | **Code khởi tạo tự sinh Gaussian "rác" dưới mặt đất** (cần kiểm chứng). `populate_modules` thêm 300k `close_points` **rải đều trong hộp cảnh, z ∈ [−25, 25] m, màu ngẫu nhiên**. Một phần lớn nằm dưới mặt đường. Lidar không phạt chúng (chúng nằm sau bề mặt), nên tia camera xuyên qua mặt đường mỏng có thể dùng chúng để "lấy màu". Chúng cũng chính là thứ cho độ sâu 20–150 m | dòng 333–338 (`n_far_points = 300_000`) |
| B'' | **Regularizer của MCMC đẩy độ đục xuống ở mọi nơi.** Vùng không có lidar thì chỉ còn loss ảnh giữ độ đục | `mcmc_opacity_reg_lambda = 0.005`, dòng 1390–1395 |
| C | **Cách render độ sâu bị lệch.** ED = Σwᵢzᵢ/Σwᵢ dùng độ sâu **tâm** Gaussian và chuẩn hoá theo độ đục. Pixel có alpha = 0 bị gán độ sâu lớn nhất. Một Gaussian dài, tâm ở xa, phủ xuống vùng gần sẽ sinh vệt sáng | dòng 1028–1030; gsplat `RGB+ED` |

---

## 1. Ba đề xuất

| | Đề xuất | Lấy ý tưởng từ | Xử lý nguyên nhân | Mức thay đổi code | Huấn luyện thêm |
|---|---|---|---|---|---|
| **P1** | Gaussian mặt đường có prior mặt phẳng cục bộ, kèm khởi tạo phủ vùng mù | AutoSplat, HUGSIM, D²GS (Road Node), RoGS | B, B', B'', một phần A | Vừa (khởi tạo + 1 loss) | ~0 |
| **P2** | Giám sát độ sâu dày cho pixel mặt đường của camera | TCLC-GS (độ sâu dày từ hình học lidar), D²GS (độ sâu đơn ảnh có độ tin cậy) | A, B | Vừa (tiền xử lý + 1 loss camera) | ~10–20% thời gian/bước |
| **P3** | Độ sâu không lệch (giao tia–mặt phẳng) + nhất quán độ sâu–pháp tuyến | PGSR | C, một phần B | Vừa (4 kênh render + 2 loss) | ~10% |

P1 sửa **bản thân các Gaussian**. P2 sửa **kết quả render** theo đúng góc nhìn camera. P3 sửa **cách đo** độ sâu, đồng thời ép bề mặt liền mạch. Ba đề xuất bổ sung cho nhau, không trùng lặp.

---

## 2. P1: Gaussian mặt đường có prior mặt phẳng cục bộ

### Ý tưởng tổng hợp từ các paper

- **AutoSplat** (ICRA 2025, thử trên PandaSet): gán nhãn Gaussian là đường hoặc bầu trời bằng cách chiếu điểm lidar vào mask Mask2Former. Loss `C = mean(|roll| + |pitch| + |s_z|)`, β = 1000. Khi dịch làn 1–3 m, FID chênh 4,8–18,9 điểm giữa có và không có ràng buộc.
- **HUGSIM**: mặt đất gồm **nhiều mặt phẳng cục bộ** (chỉ phẳng trong phạm vi ΔZ, nên theo được dốc). Loss là phương sai độ cao của các Gaussian trong mỗi mảnh. Ablation trên nuScenes: bỏ loss này thì PSNR nội suy nhỉnh hơn (28,03 so với 27,44), nhưng KID khi ngoại suy tệ hẳn (0,249 so với 0,196). Nghĩa là **metric ảnh trên view train/test không phát hiện được lỗi mặt đường**.
- **D²GS** (NeurIPS 2025): Road Node với
  - `L_plane = mean(μ_z − z̄)²`
  - `L_shape = mean(λ_n‖n − ẑ‖ + λ_f|s_min|)`, với λ_n = 10, λ_f = 1, λ_road = 0,1

  Bỏ Road Node làm AbsRel tăng từ 0,130 lên 0,154 trên Waymo.
- **RoGS**: khởi tạo mặt đường **từ quỹ đạo xe**, không cần lidar. Đây là cách phủ vùng mù.

### Cài đặt trong SplatAD

1. **Nhãn mặt đường cho điểm seed.** Trong `split_seed_points`, chiếu điểm lidar của mỗi thời điểm vào ảnh camera cùng thời điểm và tra mask đường từ SegFormer (đã có trong `splatad_tools/eval_regions.py`). Nếu sequence có nhãn semseg lidar của PandaSet thì dùng thẳng nhãn đó. Thêm `is_road` vào `gauss_params` dưới dạng tham số không học, xử lý giống `id` (dòng 604, 628). MCMC relocation sao chép mọi tham số, nên nhãn đi theo Gaussian nguồn.
2. **Bản đồ độ cao mặt đường `h(x, y)`.** Gộp điểm lidar mặt đường của các scan **train** lên lưới 0,5–1 m. Lấy trung vị z mỗi ô, làm mượt, nội suy. Ô không có điểm thì lấy độ cao ego pose trừ chiều cao cảm biến. Pháp tuyến mặt đất `n_g` lấy từ gradient của h.
3. **Phủ vùng mù (theo RoGS).** Thêm điểm seed trên một dải dọc quỹ đạo: ±8 m ngang, bước 0,2–0,25 m, z = h(x, y), màu lấy từ ảnh camera chiếu xuống. Với khoảng 500 m quỹ đạo, cỡ 150–200k điểm.
4. **Loại Gaussian rác dưới đất (nguyên nhân B').** Bỏ các `close_points` có z < h(x, y) − 0,5 m. Đây cũng là thí nghiệm E0' riêng, xem mục 5.
5. **Loss trên tập R (Gaussian mặt đường tĩnh)**, cộng vào `get_loss_dict`:

   ```
   s_min,i = min(exp(scales_i))
   n_i     = trục ứng với s_min,i (cột của R(quats_i))
   L_flat   = mean_R |s_min,i|
   L_normal = mean_R (1 − |n_i · n_g(μ_i)|)
   L_height = mean_R Huber(μ_z,i − h(μ_x,i, μ_y,i), δ = 0,1 m)
   L_road   = λ_road · (λ_f·L_flat + λ_n·L_normal + λ_h·L_height)
   ```

   Giá trị khởi đầu theo D²GS: λ_road = 0,1, λ_f = 1, λ_n = 10, λ_h = 1.

   Biến thể **P1-b** không dùng bản đồ độ cao: thay `L_height` bằng phương sai độ cao trong từng mảnh 2×2 m (kiểu HUGSIM). Biến thể này dùng khi lo bản đồ độ cao sai ở lề đường.
6. **Độ đục.** Loại tập R khỏi `mcmc_opacity_reg` (nguyên nhân B'').

### Rủi ro

- Mask đường sai (vỉa hè, lề cỏ bị gán là đường) khiến bề mặt đó bị ép phẳng sai. Cần giảm bằng cách lấy phiếu bầu trên nhiều frame.
- Gờ giảm tốc, mép vỉa hè, dốc gắt là chỗ bản đồ độ cao phải đủ mịn. Dùng Huber và lưới 0,5 m.
- `L_flat` làm Gaussian quá dẹt, có thể lộ khe hở khi nhìn rất xiên. Theo dõi tỉ lệ thủng (hole rate) ở mục 5.

---

## 3. P2: Giám sát độ sâu dày cho pixel mặt đường của camera

### Ý tưởng tổng hợp từ các paper

- **TCLC-GS** (ECCV 2024): gộp nhiều scan lidar, dựng mesh SDF, render **độ sâu dày** để giám sát Gaussian thay cho lidar thưa. Bỏ giám sát này thì AbsRel tăng từ 0,03 lên 0,37 (Waymo). Ablation đó bỏ hết giám sát độ sâu, nên không tách riêng được lợi ích của độ sâu dày.
- **D²GS**: độ sâu metric dự đoán (DepthSplat; UniDepthV2 làm phương án thay thế) được tinh chỉnh cùng Gaussian. Chỉ dùng pixel tin cậy: `max(D_cur/D_prev, D_prev/D_cur) < 2`.

Điểm chung: **đưa tín hiệu độ sâu vào tia camera**. Trong SplatAD, đây đúng là chỗ còn thiếu, vì loss lidar không bao giờ thấy tia camera.

### Cài đặt trong SplatAD

1. **Ground truth dày cho mặt đường (P2a, chính).** Với mỗi ảnh train, lấy các pixel thuộc mask đường, trừ đi hộp 3D của actor chiếu vào ảnh và giới hạn ≤ 30 m. Cắt tia của mỗi pixel với bản đồ độ cao `h(x, y)` của P1 (ray-marching rồi tinh chỉnh bằng chia đôi) để được D*. Tính trước, lưu `.npy` float16 cho mỗi ảnh. Với PandaSet khoảng 480 ảnh mỗi sequence, mất vài phút CPU.
2. **Độ sâu đơn ảnh (P2b, biến thể).** Dùng Metric3D v2, UniDepthV2 hoặc Depth Anything V2 (metric, outdoor), căn tỉ lệ theo lidar của từng ảnh (trung vị tỉ số trên các pixel có lidar). Chỉ giữ pixel thoả tiêu chí tin cậy của D²GS. Ưu điểm: phủ được cả ngoài mặt đường (vỉa hè, xe đỗ). Nhược điểm: sai số tỉ lệ ở vùng gần.
3. **Render độ sâu trong lúc train.** Đặt `output_depth_during_training=True` để camera chạy chế độ `RGB+ED`.
4. **Loss camera**, chỉ trên pixel mặt đường M:

   ```
   L_cdepth = λ_cd  · mean_M |ED − D*| / D*        (tương đối, để vùng gần có trọng lượng)
   L_acc    = λ_acc · mean_M (1 − accumulation)     (chống thủng)
   ```

   Giá trị khởi đầu λ_cd = 0,05–0,1 (cùng cỡ `depth_lambda` của lidar), λ_acc = 0,01. Bật từ khoảng bước 2000, sau khi hình học thô đã ổn định.

   Gradient của ED theo trọng số các Gaussian ở xa sẽ đẩy chúng ra khỏi tia, nên loss này **trực tiếp chống hiện tượng "ED bị kéo"**. P1 không làm được điều này, vì P1 chỉ tác động lên Gaussian được gán nhãn đường.

### Rủi ro

- P2a phụ thuộc bản đồ độ cao. Nếu h sai thì P1 và P2 cùng sai theo một kiểu. Vì vậy **phải đánh giá bằng ground truth độc lập** (mục 5).
- Mask đường lẫn xe hoặc người sẽ kéo vật thể xuống mặt đất. Cần trừ hộp actor và người đi bộ.
- Giám sát ED (đại lượng chuẩn hoá) không phạt được trường hợp độ đục thấp nhưng tỉ lệ đúng. Vì thế cần thêm `L_acc`.

---

## 4. P3: Độ sâu không lệch + nhất quán độ sâu–pháp tuyến (PGSR)

### Ý tưởng

**PGSR** (TVCG 2024) làm dẹt Gaussian bằng `L_s = |min(s)|` (λ = 100). Pháp tuyến là trục ngắn nhất, được alpha-blend thành bản đồ N. Khoảng cách camera–mặt phẳng `dᵢ = (R_cᵀ(μᵢ − T_c))ᵀ(R_cᵀnᵢ)` cũng được blend thành bản đồ 𝒟. Độ sâu tính bằng:

```
D(p) = 𝒟(p) / (N(p) · K⁻¹ p̃)
```

Đây là giao điểm tia với mặt phẳng; trọng số alpha triệt tiêu nhau. Loss nhất quán đơn view:

```
L_svgeom = mean (1 − |∇I|)² · ‖N_d(p) − N(p)‖₁
```

trong đó N_d là pháp tuyến suy từ độ sâu (tích có hướng của các điểm lân cận), λ = 0,015. Trên Tanks and Temples, độ sâu không lệch nâng F1 từ 0,38 lên 0,52.

### Vì sao hợp với bài toán

- Vệt sáng dài do Gaussian dài có tâm ở xa (nguyên nhân C) biến mất khi độ sâu là giao điểm với mặt phẳng của Gaussian, thay vì độ sâu tâm.
- `L_svgeom` phạt các lỗ thủng và bậc nhảy độ sâu trên mặt đường. Lỗ thủng sinh pháp tuyến suy từ độ sâu hỗn loạn, khác hẳn pháp tuyến render. Vậy nó ràng buộc vùng mù mà **không cần ground truth**.

### Cài đặt trong SplatAD

1. Trong `get_outputs` (dòng 920), nối thêm 4 kênh vào `colors`: `n_cam = R_cw · nᵢ` (3 kênh) và `dᵢ` (1 kênh). Tính từ `means` **sau** `_get_actor_adjusted_means`, để Gaussian của actor dùng đúng vị trí tại thời điểm render. gsplat chấp nhận số kênh tuỳ ý (`channel_chunk = 128`). Tách 4 kênh này ra trước khi đưa feature vào `rgb_decoder`.
2. **Dùng ngay, không cần train lại:** thêm chế độ độ sâu `unbiased` vào `splatad_tools/render_depth.py` cho checkpoint 084 hiện có, rồi so ED, độ sâu trung vị và độ sâu không lệch trong `depth_report.py`. Bước này cho biết ngay bao nhiêu phần lỗi là do cách đo.
3. **Khi train:** `L_s` cho Gaussian tĩnh với λ nhỏ hơn PGSR (khoảng 10, để không làm hỏng tán cây), `L_svgeom` λ = 0,015, bật sau giai đoạn đầu. Bỏ qua các loss đa view của PGSR vì đắt và khó với rolling shutter.

### Rủi ro

- Làm dẹt mọi Gaussian có thể giảm chất lượng cây và vật mảnh. Có thể chỉ áp `L_s` cho Gaussian gần mặt đất hoặc thuộc tập R.
- Pháp tuyến của Gaussian chưa dẹt không xác định rõ, nên khi dùng cho checkpoint cũ (bước 2) phải kèm bản đồ "độ dẹt" để biết vùng nào tin được.

---

## 5. Kế hoạch thí nghiệm

### Bước 0: Chẩn đoán trên checkpoint 084 hiện có (Kaggle, khoảng 30 phút, không train)

1. Đếm Gaussian tĩnh có tâm nằm dưới mặt đường hơn 0,5 m, kèm độ đục và kích thước của chúng. Render lại độ sâu khi **tắt** nhóm này: nếu mảng sáng biến mất, nguyên nhân B' được xác nhận.
2. Render độ sâu không lệch (P3, bước 2), so với ED và độ sâu trung vị.
3. Thống kê tỉ lệ dài/ngắn và hướng của Gaussian quanh mặt đất trong 0–15 m.

**Kết quả bước 0 trên 084** (notebook 04, thư mục `084diagnous_result/`):

- Mặt đường 0–10 m: ED sai >15% ở 38% pixel (camera trước) và 80–81% pixel (camera trái, phải); báo xa ≥1,5 lần ở 18% và 70–71%. Ảnh train sai như ảnh eval.
- Độ đục tích luỹ ≈ 1 ở mọi pixel, nhưng 21–28% trọng số tia camera rơi vào Gaussian dưới mặt đất. Tắt nhóm này thì độ sâu **tệ hơn** (93–98% pixel sai), vì phần trọng số đó chuyển sang thứ còn xa hơn.
- Lớp Gaussian sát mặt đất có độ đục trung vị 0,20, cạnh dài trung vị 4 cm.
- Độ sâu không lệch (P3) không giúp: 38% → 47%.

**Kết luận:** lớp mặt đường gần xe **bị rò**. Đây là gốc của mảng sáng; Gaussian dưới đất chỉ là triệu chứng. Vì vậy ưu tiên E2 (P2a kèm E0' và không phạt độ đục lớp mặt đường) trước P1/P3. E2 được cài trong `splatad_tools/splatad_e2.py` và notebook 05.

**Kết quả E2 vòng 1 trên 084** (notebook 05, thư mục `e2_084_result/`; 10001 bước như gốc; đo frame eval, D\* từ lidar eval):

| | Gốc | E2 (1+2+3, λ 0,1) | E0' (chỉ 2) |
|---|---|---|---|
| ED sai >15%, mặt đường 0–10 m (trước / trái / phải) | 35 / 81 / 80% | **1,0 / 0,3 / 0,5%** | 98 / 95 / 98% |
| Trọng số tia rơi xuống dưới đất | 21–28% | 2–4% | 6–11% |
| Lớp sát đất: độ đục trung vị; số Gaussian | 0,205; 1,49 triệu | 0,835; **2,34 triệu (54%)** | 0,200; 1,43 triệu |
| PSNR / SSIM / LPIPS toàn bộ ảnh eval | 23,79 / 0,688 / 0,341 | 23,75 / 0,680 / 0,349 | 23,90 / 0,688 / 0,340 |

- E2 đạt tiêu chí (pixel sai giảm ≥ một nửa, PSNR giảm < 0,3 dB). Còn sót: `right_camera` 10–20 m sai 9,5% (bãi đỗ xe sau bồn cây).
- E0' tệ hơn gốc → xác nhận gốc lỗi là mặt đường không đục; bỏ init dưới đất mà không làm đục thì tia xuyên tới thứ còn xa hơn.
- Cái giá: SSIM −0,007, LPIPS +0,008. Giả thuyết: mặt đường đục và không bị phạt độ đục nên MCMC tái sinh dồn Gaussian về đó.
- Vòng 2 (notebook 05): `e2_reg` (1+2, giữ phạt độ đục) và `e2_l05` (λ 0,05) để tách vai trò thay đổi 3 và λ.

**E3 đã cài và đã chạy** (notebook 06 trên Kaggle; chế độ bài báo trên server, kết quả ở mục "Kết quả chế độ bài báo" bên dưới): E2 đầy đủ + P1 dạng bản đồ độ cao cục bộ, theo ý tưởng "coi mặt đường là bề mặt hình học,
thêm điểm giả ở vùng lidar không phủ, ép Gaussian đường dẹt và nằm theo mặt đường":

| # | Cài đặt (`splatad_e2.py --e3-*`) | Chọn thế này vì |
|---|---|---|
| Ô đường | Tia camera trên mask SegFormer cắt bản đồ độ cao (lidar train) → bỏ phiếu ô 0,5 m; ô đường khi ≥ 3 phiếu và ≥ 60% phiếu là "đường" | lọc theo cả lidar (độ cao) lẫn ảnh (ngữ nghĩa) |
| Mặt đường | Bản đồ độ cao cục bộ (nâng thêm trung vị lệch so với lidar mặt đường, ~1 cm), pháp tuyến từ độ dốc; **không** dùng 1 mặt phẳng | đường có độ vồng, dốc; notebook vẫn đo sai lệch nếu dùng 1 mặt phẳng |
| Điểm giả | Ô đường chưa có điểm lidar → k×k điểm (mặc định 2×2) trên bề mặt, màu lấy từ ảnh; tổng số Gaussian không vượt gốc | chỉ có ở nơi bản đồ có giá trị (lấp lỗ ≤ 3 m) |
| Dẹt | relu(log s_min − log 3 mm) | có sàn 3 mm thay vì ép = 0 (tránh suy biến hiệp phương sai) |
| Pháp tuyến | 1 − \|n_G · n_đường\| | đĩa song song mặt đường |
| Neo mềm | Huber((z − h)·n_z / 3 cm) thay vì đóng băng vị trí | bản đồ có sai số vài cm; MCMC vẫn được dịch chuyển Gaussian |

Áp cho Gaussian tĩnh trên ô đường, cách mặt đất ≤ 0,3 m; λ 0,1, cùng lịch tăng dần với loss độ sâu. Run đối chứng `e3_nd` tắt loss
độ sâu để biết chỉ hình học có đủ làm mặt đường đục hay không. Hình minh hoạ + video: `splatad_tools/e3_visuals.py`.

**Điều kiện train so với bài báo SplatAD** (đối chiếu `method_configs.py`, `models/splatad.py` của neurad-studio và `config.yml`
các run):

| | Bài báo / code gốc | Mặc định notebook 05, 06 | `PAPER = True` |
|---|---|---|---|
| Độ phân giải tăng dần (1/4 → 1/2 ở bước 3000 → đầy đủ ở 6000) | có | giống | giống |
| Learning rate (Gaussian cố định, riêng vị trí giảm mũ trong code; tham số khác warm-up + giảm mũ, vd quỹ đạo actor 1e-3 → 1e-4, warm-up 2500) | có | giống, nhưng dừng ở 10k nên chưa giảm hết | giống |
| MCMC tối đa | 5 triệu | 3 triệu (VRAM T4) | 5 triệu (`PAPER_CAP`) |
| Số bước | 30001 (MCMC ngừng thêm/dời Gaussian ở bước 15000) | 10001 (MCMC chạy đến hết) | 30001 |

Mọi model (gốc, E2, E3) luôn train cùng điều kiện với nhau → so sánh công bằng ở cả hai chế độ; chỉ chế độ bài báo mới đặt
cạnh bảng số của bài báo được.

### Kết quả chế độ bài báo (server RTX 6000 Ada, 30001 bước, tối đa 5 triệu Gaussian)

**Dữ liệu và cách chạy:**
- Thư mục `server_results/paper_084/`. Bảng đầy đủ ở `compare/compare.md`, hình và video ở `visuals/`, chẩn đoán từng model ở `diag/<run>/`.
- 4 run train cùng điều kiện, cùng commit code (ghi trong `run_config.json`). Cả 4 đều chạm trần 5 triệu Gaussian.
- Mỗi run khoảng 1 giờ; riêng `base` mất 103 phút vì GPU đang có tiến trình khác dùng chung. Việc này chỉ ảnh hưởng thời gian, không ảnh hưởng kết quả.
- Đo trên frame eval, D\* dựng từ lidar eval.

**Độ sâu mặt đường 0–10 m** (pixel ED sai >15% / báo xa ≥1,5×):

| camera | base | e2 | e3 | e3_nd |
|---|---|---|---|---|
| front | 45 / 30% | 0,2 / 0,0% | 0,3 / 0,0% | 96 / 93% |
| left | 77 / 66% | 0,2 / 0,0% | 0,1 / 0,0% | 91 / 86% |
| right | 66 / 54% | 1,1 / 0,0% | 0,3 / 0,0% | 96 / 94% |

**Chất lượng ảnh** (toàn bộ ảnh eval, mọi camera):

| | base | e2 | e3 | e3_nd |
|---|---|---|---|---|
| PSNR / SSIM / LPIPS | 24,17 / 0,699 / **0,262** | 23,89 / 0,690 / 0,281 | 23,99 / 0,694 / 0,287 | 24,00 / 0,692 / 0,282 |
| PSNR vùng đường front / left / right (dB) | 27,45 / 25,47 / 29,28 | 27,23 / 25,12 / 29,05 | 27,35 / 25,39 / **29,40** | 27,33 / 25,28 / 29,38 |
| FID dịch làn 2 m / 3 m | 82,8 / 101,9 | 85,0 / 101,0 | **82,5 / 98,6** | 84,1 / 101,6 |
| FID dịch dọc 1 m | 102,2 | 101,5 | 99,5 | **97,4** |
| FID dịch actor (xoay / tịnh tiến) | **73,0 / 68,7** | 76,7 / 70,7 | 76,1 / 72,1 | 74,9 / 69,9 |

**Gaussian mặt đường** (dùng chung các ô đường của E3):

| | base | e2 | e3 |
|---|---|---|---|
| Số Gaussian mặt đường (% tổng) | 1,05 triệu (21%) | 1,66 triệu (33%) | 1,75 triệu (35%) |
| Lớp sát đất ±0,3 m (mọi Gaussian) | 1,75 triệu | 3,16 triệu | 3,19 triệu |
| Độ đục trung vị | 0,26 | 1,00 | 1,00 |
| Độ dày / cạnh dài trung vị | 2,3 mm / 4,1 cm | 1,2 mm / 2,5 cm | 1,0 mm / 2,8 cm |
| Cách mặt đường / lệch pháp tuyến trung vị | 2,3 cm / 61° | 2,2 cm / 63° | **0,0 cm / 1,2°** |
| Gaussian dưới đất > 0,5 m | 66 nghìn | 19 nghìn | 18 nghìn |

**Độ kín của lớp đường:** pixel 0–10 m sai >15% khi **tắt Gaussian dưới đất > 0,5 m**. Phép đo này lộ ra phần tia lọt qua lớp đường mà độ sâu trung bình (ED) che mất.

| camera | base | e2 | e3 | e3_nd |
|---|---|---|---|---|
| front 5–10 m | 83% | **21%** | 57% | 96% |
| left 0–5 / 5–10 m | 91 / 93% | **13 / 13%** | 48 / 39% | 97 / 88% |
| right 0–5 / 5–10 m | 88 / 93% | **22 / 32%** | 75 / 70% | 98 / 96% |

**Kết luận:**

1. **E2 và E3 đạt tiêu chí độ sâu.** Pixel sai 0–10 m giảm từ 45–77% xuống 0,1–1,1%. Mảng sáng biến mất. Gaussian dưới đất giảm 3,5 lần.
2. **Ảnh có giá phải trả.**
   - PSNR giảm 0,2–0,3 dB; LPIPS tăng 7–10%, đây là thiệt hại lớn nhất.
   - E2 **trượt** tiêu chí PSNR ở front_camera (−0,36 dB). E3 **đạt** (−0,24 dB), và PSNR vùng đường của E3 gần bằng base.
   - Giả thuyết: ngân sách Gaussian dồn sang mặt đường (lớp sát đất từ 35% lên 63% tổng số) nên phần còn lại của cảnh thiếu Gaussian (H4).
3. **E3 nhỉnh hơn E2** về ảnh và góc nhìn mới (PSNR +0,1 dB, FID dịch làn và dịch dọc thấp hơn), hình học mặt đường gọn (pháp tuyến 1°). Nhưng:
   - E3 thua E2 về LPIPS và **độ kín**;
   - chỉ có 1 seed, nên chênh 0,1 dB / 2–3 điểm FID chưa đủ để kết luận.
4. **`e3_nd` thất bại.** Độ sâu báo xa, trung vị 3–49 lần tuỳ camera và khoảng cách (mặt đường hiện ra ở khoảng 100 m), dù Gaussian mặt đường "hoàn hảo": độ đục 1,0, dày 1 mm, lệch pháp tuyến 1°. → Các loss hình dạng của P1 **không tự tạo ra một bề mặt kín**. Đóng góp chính về hình học là loss độ sâu P2a.
5. **Trên Kaggle (10001 bước, trần 3 triệu)**, E3 còn sai 13–22% ở 0–10 m (`e3_084_result/compare.md`), kém xa E2. Ở 30k bước thì E3 bằng E2. Chưa rõ do số bước hay do trần Gaussian.
6. **Lưu ý khi đọc kết quả:**
   - Chỉ số độ sâu đo đúng đại lượng mà loss P2a tối ưu, chỉ khác là dùng frame và lidar eval. Nó chứng minh model tổng quát hoá sang view eval, chưa phải bằng chứng độc lập.
   - Cần thêm ground truth độc lập (PandarGT, so trực tiếp với lidar eval) và nhiều seed.

### Chẩn đoán sau chế độ bài báo: vì sao độ sâu đúng mà lớp đường vẫn rò (giả thuyết, chưa đo trực tiếp)

> **Sửa 01/12/2026:** "loss pháp tuyến ép thành một tờ phẳng nên rò" không đúng nếu đứng một mình: `e2nf` và `r1` cũng có loss pháp tuyến mà kín ngang hoặc hơn E2. Phần rò thêm của E3 đi cùng neo + điểm giả ([docs/03 mục 5.6 và 5.10](03_bao_cao_E2_E3_mat_duong_paper_084.md)).

- **Loss độ sâu chỉ ràng buộc độ sâu trung bình** ED = Σwᵢzᵢ / Σwᵢ.
  - Ví dụ, với D\* = 5 m: 60% tia dừng ở lớp đường, 40% dừng ở Gaussian ngay dưới đất. ED chỉ lệch khoảng 12%, vẫn tính là "đúng".
  - Nhưng nếu 40% đó lọt tới vật ở 100 m thì ED sai gấp nhiều lần. Tắt Gaussian dưới đất chính là để lộ ra trường hợp này.
- **E2 rò ít hơn E3 vì cách xếp lớp đường khác nhau** (số lượng, kích thước, độ đục gần như bằng nhau):
  - E2 tự xếp thành một lớp dày vài cm (cách mặt đường 2,2 cm, nghiêng lộn xộn). Tia đi qua nhiều tầng, và phần lọt qua là tích của các tầng: (1 − che)ⁿ.
  - Loss neo (δ = 3 cm) và loss pháp tuyến của E3 ép mọi Gaussian thành **một tờ phẳng duy nhất**. Khe hở trên tờ là lỗ xuyên thẳng.
- **Các loss E3 chỉ áp trong dải ±0,3 m.** Cách rẻ nhất để vá lỗ là đặt Gaussian ở dưới dải (tự do) làm "đỡ". Dấu hiệu:
  - ở E3, phần độ đục đến từ Gaussian dưới đất là 2,7–8,8%, ở E2 là 1,2–5,2%, dù số Gaussian dưới đất bằng nhau;
  - PSNR vùng đường giảm nhiều hơn khi tắt chúng.
- **Rò nặng nhất ở 0–5 m, camera trái/phải**, và giảm khi ra xa. Vùng này là vùng mù lidar (E3 chỉ có 2.694 điểm giả cho 5.902 m² đường) và chỉ được nhìn từ gần, từ ít góc.
- **Giả thuyết antialias yếu đi.** Hệ số bù antialias làm Gaussian mỏng bị mờ thì phải làm rò tăng khi ra xa, nhưng thực tế rò giảm.
- **Sửa một hiểu nhầm:** `--e3-floor` là ngưỡng **một chiều**. Loss dẹt relu(log s_min − log floor) chỉ phạt Gaussian dày hơn 3 mm. Thực tế Gaussian xuống 1 mm, và tăng floor không làm chúng dày lên.

### Ground truth đánh giá (không dùng lại dữ liệu train)

- **Ground truth vùng mù:** gộp điểm lidar mặt đường từ các scan thuộc **eval split** (SplatAD không train trên chúng), chiếu vào ảnh eval. Bản đồ độ cao của P1/P2 chỉ dựng từ scan **train**.
- **Ground truth độc lập cho `front_camera`:** lidar **PandarGT** (hướng trước), lidar này không được dùng khi train.

### Ma trận thí nghiệm (scene 084, thêm 1 scene có nhiều mặt đường gần nếu đủ thời gian)

| Mã | Cấu hình | Mục đích |
|---|---|---|
| E0 | SplatAD gốc, train lại cùng seed | Baseline công bằng |
| E0' | E0, bỏ `close_points` dưới mặt đất | Kiểm chứng nguyên nhân B' (rẻ nhất) |
| E1 | E0' + P1 | Hiệu quả của prior mặt đường |
| E2 | E0' + P2a | Hiệu quả của giám sát độ sâu camera |
| E3 | E0' + P1 + P2a | Kết hợp |
| E4 | E0' + P3 (train) | Hiệu quả của độ sâu không lệch + nhất quán pháp tuyến |
| E5 | E0' + P1 + P2a + P3 | Cấu hình đầy đủ |
| (tuỳ chọn) | E3 với P2b thay P2a; E1 với P1-b | Độ nhạy với nguồn độ sâu và bản đồ độ cao |

Mỗi lần chạy mất khoảng 1 giờ train (10001 bước, Kaggle 2×T4) và 20–30 phút render + báo cáo. Toàn bộ ma trận chính cần khoảng 9–10 giờ GPU.

### Metric

1. **Hình học mặt đường theo khoảng cách** (0–5, 5–10, 10–20, 20–40 m), trên ảnh eval:
   - AbsRel, RMSE, δ<1,25
   - **tỉ lệ pixel sai >15%**
   - tách theo ED, độ sâu trung vị và độ sâu không lệch
2. **Tỉ lệ thủng:** phần trăm pixel đường có accumulation < 0,5.
3. **Độ cao và pháp tuyến:** RMSE độ cao (cm) và góc pháp tuyến của điểm mặt đường render, so với ground truth.
4. **Ổn định theo thời gian:** độ dao động độ sâu của cùng một điểm đường qua các frame liên tiếp.
5. **Không làm hỏng phần khác:**
   - ảnh: PSNR, SSIM, LPIPS (toàn ảnh và vùng đường)
   - dịch làn: FID và độ phẳng mặt đường (đã có trong `depth_report.py`)
   - lidar: sai số độ sâu trung vị, Chamfer

### Tiêu chí thành công (đề xuất, sẽ chỉnh sau E0)

- 0–10 m: tỉ lệ pixel sai >15% giảm ít nhất một nửa so với E0; tỉ lệ thủng < 5%.
- PSNR test không giảm quá 0,3 dB; metric lidar không xấu đi.
- Khi dịch làn: FID không tăng, mặt đường phẳng hơn.

### Thứ tự đề xuất

Bước 0 → E0/E0' → E1 → E2 → E3 → E4/E5.

P1 và P2a dùng chung bản đồ độ cao, nên làm liên tiếp. P3 làm sau cùng vì thay đổi nhiều đến các vùng khác ngoài mặt đường.

**Trạng thái:**

| Mã | Trạng thái |
|---|---|
| Bước 0, E0, E2, E3 | Xong (Kaggle 10k + chế độ bài báo 30k) |
| E0' | Mới chạy 10k |
| E1 | Có `e3_nd` gần tương đương |
| E4, E5, P2b, P1-b, vòng 2 (`e2_reg`, `e2_l05`) | Chưa chạy. `r1` (docs/03) = `e2_reg` + pháp tuyến + dẹt, trả lời phần lớn câu hỏi về thay đổi 3 |

Kế hoạch tiếp theo ở mục 6.

---

## 6. Vòng tiếp theo: giả thuyết cần kiểm chứng và đề xuất mới

> **Cập nhật 01/12/2026.** Mục này là kế hoạch viết trước vòng cuối; kết quả nằm ở [docs/03 mục 5.6–5.10](03_bao_cao_E2_E3_mat_duong_paper_084.md). Trạng thái:
>
> | # | Kết quả |
> |---|---|
> | H1, H2 | Chưa đo A_đường và nơi tia rò dừng. Trọng số sau mặt đường 1–10 m: base 18,7%, `e3_nd` 30,3%, `e2` 1,6%, `e3` 2,9% (Bảng 6b) |
> | H3 | Một phần. Pháp tuyến + dẹt một mình **không** gây rò (`r1` 1,3%). Rò tăng đi cùng neo + điểm giả ở cả hai cặp (`e2nf` → `e3`: 1,5 → 2,9%; `r1` → `r5`: 1,3 → 3,9%). E3-δ10 không chạy |
> | H4 | Ngân sách đúng là nguyên nhân, do **miễn phạt độ đục** (thay đổi 3): bỏ nó (`r1`), LPIPS ngoài đường về mức gốc. LPIPS còn tăng 0,011 ở mặt đường vì đường mịn hơn |
> | H5 | Chưa chạy seed khác |
> | H6 | Chưa chạy scene khác; kế hoạch là `base` + `r1` trên 10 scene |
> | H7 | **Xong.** Kết luận độ sâu giữ nguyên với điểm lidar thật và PandarGT |
> | P4 | Không cần cho `r1` (độ kín đã đạt). P1' (seed dày), P5, P6, P7, P8, P9, E6–E9: không làm |
>
> Model chốt: `r1`, trượt LPIPS 0,0010 so với tiêu chí 6.5, các tiêu chí còn lại đạt (không đo A_đường). Chỗ `r1` còn yếu (dịch làn 3 m, right_camera) là vùng chưa được right_camera thấy khi train, đúng loại góc nhìn **P7** nhắm tới nhưng P7 chưa chạy.
>
> **Cập nhật 06/12/2026:** P7 đã cài và chạy (`--vc`, dịch ngang 0,5–2 m, chỉ phạt khi độ sâu render xa hơn 1,05·D\*, không nâng camera), cùng loss giới hạn độ rộng Gaussian mặt đường 10 cm (mới, không có trong danh sách đề xuất). Model chốt cuối là **`r13`** = `r1` + loss độ rộng (cả Gaussian dưới mặt đường) + P7: Bad₁₅ trung bình 54 góc nhìn dịch làn 67,9% (gốc) → 16,6% (`r1`) → 7,8%; LPIPS +0,015 so với gốc. Chi tiết: [docs/03 mục 3.4, 5.11](03_bao_cao_E2_E3_mat_duong_paper_084.md).

Kết quả chế độ bài báo đặt ra hai việc mới:
- **Lớp đường vẫn rò.** Loss độ sâu chỉ ràng buộc độ sâu trung bình nên không phát hiện được chỗ rò.
- **Ảnh kém đi.** LPIPS +7–10%, có thể do ngân sách Gaussian dồn sang mặt đường.

Mục tiêu vòng này là **làm lớp đường kín thật sự mà không mất chất lượng ảnh**.

### 6.1 Giả thuyết cần kiểm chứng

| # | Giả thuyết | Cách kiểm chứng | Cần train? |
|---|---|---|---|
| H1 | Lớp đường (nhất là ở `e3_nd`) có khe hở; tia lọt qua rồi dừng ở vật rất xa | Render thêm kênh chỉ thị "Gaussian thuộc dải ±0,3 m" → A_đường = phần độ đục do riêng lớp đường đóng góp trên mỗi pixel. Dự đoán: `e3_nd` có A_đường < 0,5 ở phần lớn pixel; `e2` ≈ 1 | Không |
| H1b | Hệ số bù antialias làm Gaussian rất mỏng bị mờ | Phân bố hệ số bù của Gaussian đường; render lại ở chế độ `classic`. (Đã yếu đi vì rò giảm khi ra xa) | Không |
| H2 | Tia rò ở `e3_nd` dừng ở Gaussian xa phía sau / dưới đất ngoài vùng bản đồ | Với mỗi tia, tìm các Gaussian mang phần lớn trọng số phía sau D\*: khoảng cách, độ cao so với mặt đường | Không |
| H3 | E3 rò hơn E2 vì loss neo + loss pháp tuyến ép lớp đường thành một tờ duy nhất (E2 là lớp dày nhiều tầng) | Histogram độ cao của Gaussian trong dải (E2 trải rộng, E3 dồn thành đỉnh tại 0); số Gaussian lớp đường mà mỗi tia đi qua; độ cao của các Gaussian "đỡ" tia ở E3 (dự đoán: ngay dưới mép dải) | Không. Khẳng định bằng E3-δ10 |
| H4 | LPIPS kém đi vì ngân sách Gaussian dồn sang mặt đường. MCMC bốc vị trí mới tỉ lệ theo độ đục, nên mặt đường đục 1,0 hút Gaussian mới thành vòng lặp tự khuếch đại | PSNR/SSIM/LPIPS theo vùng (đường, xe, cây, nhà, trời) bằng mask SegFormer: kém đi ngoài đường → đúng; kém đi ở đường → xung đột loss | Không. Khẳng định bằng E7 |
| H5 | Chênh lệch E2/E3 (0,1 dB, 2–3 điểm FID) là thật | Thêm 1–2 seed cho base, e2, e3; báo cáo trung bình ± độ lệch | Có |
| H6 | Kết quả tổng quát cho scene khác | `base` + biến thể tốt nhất trên 1–2 sequence khác (danh sách ở notebook 02) | Có |
| H7 | Độ sâu đúng không chỉ vì đo bằng đúng đại lượng đã tối ưu | So độ sâu render với **điểm lidar eval thật** (không qua bản đồ độ cao) và với **PandarGT** (front, không dùng khi train); sai số lidar do model render | Không |

H1–H4 và H7 chạy trên 4 checkpoint đã có trên server, khoảng 30–60 phút.

### 6.2 Đề xuất mới

| Mã | Đề xuất | Nhắm vào | Chi phí |
|---|---|---|---|
| **P1'** | **Sửa E3 theo đúng đề xuất P1 ban đầu.** Neo mềm với δ = 10 cm (đã cài là 3 cm) để lớp đường dày được vài cm; phủ vùng mù bằng seed dày dọc quỹ đạo (±8 m, bước 0,2–0,25 m, khoảng 150–200 nghìn điểm, theo RoGS) thay vì 2.694 điểm giả | H3, rò ở 0–5 m | Thấp |
| **P4** | **Loss điểm dừng của tia trên lớp đường.** Thêm 1 kênh render chỉ thị Gaussian lớp đường; `L = mean_pixel đường (1 − A_đường)`. Biến thể: phạt phần trọng số sau D\* + ε (kiểu loss line-of-sight của Urban Radiance Fields / phân bố điểm dừng của DS-NeRF). Thay cho `L_acc` của P2: `1 − accumulation` vô tác dụng vì độ đục tích luỹ đã ≈ 1 ở mọi model, vấn đề là tia dừng sai chỗ | Rò (H1) | Thấp |
| **P5** | **Bỏ MCMC cho mặt đường + ngân sách riêng.** Hai biến thể:<br>• **A**: Gaussian đường không được bốc làm đích khi MCMC thêm hoặc dời Gaussian (xác suất = 0), nhưng vẫn được dời đi khi chết;<br>• **B**: lưới Gaussian đường cố định khoảng 10 cm (kích thước trong mặt phẳng ≥ ô), loại khỏi cả thêm, dời và nhiễu của MCMC, chỉ học màu, độ đục, kích thước và độ lệch cao nhỏ; ngân sách tách riêng (ví dụ 1 triệu cho đường + 5 triệu cho phần còn lại).<br>Rủi ro: MCMC đang là cơ chế vá khe hở, nên chỉ bỏ MCMC mà không khởi tạo dày (A đơn lẻ) có thể làm rò nặng hơn | H4 (LPIPS); B còn bảo đảm phủ kín | A thấp, B vừa |
| **P6** | **Bộ lọc 3D của Mip-Splatting:** giới hạn kích thước nhỏ nhất của Gaussian theo tần số lấy mẫu của camera | Gaussian 2 cm quá nhỏ gây khe hở, răng cưa khi dịch làn | Thấp |
| **P7** | **Giám sát D\* ở camera ảo.** D\* tính được cho mọi góc nhìn chỉ từ bản đồ độ cao, không cần ảnh thật. Mỗi bước render thêm camera dịch ngang 1–3 m / nâng 1 m, áp loss độ sâu (và P4) trên ô đường chiếu vào ảnh | Góc nhìn dịch làn, đúng chỗ FID đo nhưng hiện không có giám sát | Thấp |
| **P8** | **Nhất quán hình học đa view:** chiếu ảnh camera A sang B bằng độ sâu render, so màu với ảnh B (phần đa view của PGSR) | Vùng mù lidar, không cần ground truth | Vừa–cao (rolling shutter) |
| **P9** | **Mặt đường là bề mặt thật:** surfel 2DGS hoặc mesh height-field có texture (kiểu RoMe) | Kín theo định nghĩa | Cao (sửa rasterizer camera + lidar) |
| P10 | Prior từ mô hình sinh cho góc nhìn mới (DriveDreamer4D, ReconDreamer, StreetCrafter) | Ảnh dịch làn | Rất cao, ngoài phạm vi |

**Còn lại từ kế hoạch ban đầu:**
- E4/E5 (P3 khi train). Lưu ý: `L_svgeom` phạt lỗ và bậc nhảy độ sâu, có thể giúp độ kín.
- P2b (độ sâu đơn ảnh, giám sát cả vùng ngoài đường).
- P1-b (phương sai độ cao theo mảnh 2×2 m).
- Trừ hộp 3D của actor khỏi mask đường.
- Vòng 2 (`e2_reg`, `e2_l05`) và E0' ở chế độ bài báo.

P4, P5, P7 cài được trong `splatad_tools/splatad_e2.py` theo cùng kiểu vá lúc chạy (không sửa neurad-studio). Hiện **chưa cài** P1' (seed theo quỹ đạo), P4, P5, P6, P7.

Tên paper trong bảng ghi theo hiểu biết, **chưa kiểm tra lại trích dẫn**.

### 6.3 Ma trận thí nghiệm vòng 3 (chế độ bài báo, server; khoảng 1 giờ/run, 2 GPU song song)

| Mã | Cấu hình | Trả lời |
|---|---|---|
| E3-δ10 | E3, `--e3-delta 0.10` | H3: nới neo có làm lớp đường kín như E2 không |
| E3-dense | E3 + seed dày dọc quỹ đạo (P1') | Rò ở vùng mù 0–5 m |
| E6 | E3 + P4 | Loss điểm dừng có làm kín lớp đường không |
| E6-nd | `e3_nd` + P4 (không loss độ sâu) | P4 một mình có đủ thay loss độ sâu không |
| E7 | E3 + P5-A | H4: lấy lại LPIPS? Rò có tăng? |
| E8 | P2a + P4 + P5-B (lưới đường cố định) | Kín + ngân sách riêng |
| E9 | Tốt nhất của E6–E8 + P7 | FID dịch làn |
| Seed | base, e2, e3 × 2 seed | H5 |
| Vòng 2 | `e2_reg`, `e2_l05`, E0' | Vai trò từng thay đổi của E2 |
| Scene 2 | base + tốt nhất | H6 |

### 6.4 Đánh giá bổ sung

- **Độ kín là chỉ số chính thức:**
  - pixel sai khi tắt Gaussian dưới đất;
  - A_đường trung bình và % pixel có A_đường < 0,9.
- **Ground truth độc lập:** PandarGT cho front_camera; so trực tiếp với điểm lidar eval.
- **Độ sâu:** AbsRel, RMSE, δ < 1,25 theo khoảng cách.
- **Mặt đường:** RMSE độ cao, góc pháp tuyến so với ground truth.
- **Ổn định theo thời gian:** độ sâu của cùng một điểm đường qua các frame liên tiếp.
- **Ảnh theo vùng:** PSNR / SSIM / LPIPS cho đường, xe, cây, nhà, trời.
- **Lidar:** sai số độ sâu, Chamfer.
- **Dịch làn:** FID và độ phẳng mặt đường.
- **Mọi chỉ số:** trung bình ± độ lệch qua các seed.

### 6.5 Tiêu chí thành công (cập nhật)

| Tiêu chí | Ngưỡng |
|---|---|
| Pixel sai 0–10 m | Như cũ: giảm ≥ một nửa so với base |
| Độ kín: pixel sai khi tắt Gaussian dưới đất, 0–10 m | ≤ 30% mọi camera |
| A_đường trung vị | ≥ 0,9 |
| PSNR | Không giảm quá 0,3 dB |
| LPIPS | Không tăng quá 0,01 so với base |
| FID dịch làn 2–3 m | Không tăng |

### 6.6 Thứ tự

> **Cập nhật 30/11/2026:** kế hoạch dưới đây được thay bằng vòng cuối ở [docs/03 mục 5.8](03_bao_cao_E2_E3_mat_duong_paper_084.md): phép đo không train (`nvs_check.py`, gồm H7) và 5 run `r1 r2 r2b r3 r4`. P4 và P5-A chỉ cài nếu kết quả vòng đó cần; P7, E8, E9 không làm trong vòng này.

1. **Không train:**
   - viết script chẩn đoán H1, H2, H3, H4, H7, chạy trên 4 checkpoint đã có;
   - cài P4, P5-A, P7 và seed theo quỹ đạo vào `splatad_e2.py`.
2. **Server, đợt 1** (khoảng 3 giờ, 2 GPU song song): E3-δ10, E6, E7, E3-dense, E6-nd. Chẩn đoán ở bước 1 sẽ quyết định ưu tiên trong đợt này.
3. **Server, đợt 2:** E8, E9, seed (H5), vòng 2.
4. **Sau cùng:** scene 2 (H6), E4/E5 (P3), P2b.

---

## 7. Các method đã xem nhưng không chọn để thử ngay

| Method | Lý do |
|---|---|
| DHGS (SDF + hai mô hình Gaussian, trộn theo độ sâu) | Phải tách đường và phần còn lại thành hai model, trộn cả ở camera lẫn rasterizer lidar của SplatAD, nên thay đổi lớn. Ý tưởng prior bề mặt đã có trong P1 dưới dạng bản đồ độ cao, nhẹ hơn. Paper không báo metric độ sâu hay vùng gần |
| TCLC-GS đầy đủ (octree SDF + marching cubes) | Nặng. P2a là phiên bản rút gọn chỉ cho mặt đường |
| D²GS đầy đủ (Depth Enhancer dùng diffusion Marigold) | Khoảng 8–10 giờ trên GPU lớn, không vừa Kaggle T4. Giữ lại phần Road Node (P1) và tiêu chí tin cậy (P2b) |
| ReconDreamer++ | Dùng mô hình sinh, mục tiêu chính là quỹ đạo mới; quá nặng |
| RoGS | Chỉ dựng mặt đường, không phải method cả cảnh. Đã dùng ý tưởng khởi tạo theo quỹ đạo trong P1 |
| StreetSurfGS, DeSiRe-GS | Không có cơ chế riêng cho mặt đường vùng gần; phải đổi biểu diễn (octree, PVG) |

## Nguồn

- AutoSplat: <https://arxiv.org/abs/2407.02598>
- HUGSIM: <https://arxiv.org/abs/2412.01718>
- D²GS: <https://arxiv.org/abs/2510.25173>
- RoGS: <https://arxiv.org/abs/2405.14342>
- TCLC-GS: <https://arxiv.org/abs/2404.02410>
- PGSR: <https://arxiv.org/abs/2406.06521>
- DHGS: <https://arxiv.org/abs/2407.16600>
- ReconDreamer++: <https://arxiv.org/abs/2503.18438>
- StreetSurfGS: <https://arxiv.org/abs/2410.04354>
- DeSiRe-GS: <https://arxiv.org/abs/2411.11921>
