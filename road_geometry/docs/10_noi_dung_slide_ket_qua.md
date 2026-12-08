# Nội dung slide: Kết quả và thảo luận (phương pháp đề xuất so với SplatAD gốc)

Cập nhật 06/12/2026: phương pháp đề xuất là model chốt mới `r13` (`r1` + loss độ rộng Gaussian + camera ảo, docs/03 mục 3.4, 5.11). `r1` (bản trước) giữ làm cột tham khảo. PandaSet scene 084, frame eval.
Số liệu:
- ảnh, FID, lidar thật: `server_results/lanecheck/eval/r13/` và docs/03 Bảng 20;
- dịch làn: `server_results/lanecheck/out/<model>/summary.txt`, `server_results/lanecheck/figs/index.csv` (docs/03 Bảng 18, 19);
- `base`, `r1`: `server_results/paper_084/compare/compare.md`, `compare/flatness.md`.

Bad₁₅ theo khoảng cách, độ gồ ghề R, lệch pháp tuyến θ của `r13`: `lanecheck/diag.sh`, bảng `server_results/lanecheck/diag/compare_full/` (`compare.md`, `flatness.md`, `nvs_check.md`; dựng bằng `python road_geometry\lanecheck\cmp_local.py r13`).

**Đã dựng trên Canva theo `r13` (06/12/2026).** Biểu đồ, bảng và nhãn dùng hình khối và chữ gốc của Canva nên sửa được. Ảnh ghép không có chữ, dựng bằng `presentation/make_results_r13.py` → `presentation/figs_results_r13/` (mediaId trong `media_ids.txt`). Lệnh thao tác Canva sinh bằng `presentation/make_results_canva_ops.py` → `presentation/canva_results/`. Ảnh xuất để kiểm tra nằm ở `presentation/export_results_r13/`. Mỗi slide 21–35 và trang phụ lục có ghi chú thuyết trình trong Canva.

**Bố cục phần Kết quả trên deck (slide 20–37):**

| Slide | Nội dung |
|---|---|
| 20 | Tiêu đề phần Kết quả |
| 21 | Video SplatAD gốc (chưa có video của `r13`) |
| 22 | Ảnh, độ sâu và sai số độ sâu của gốc và `r13`, camera trước, frame eval 10 |
| 23 | Metric: độ sâu, ảnh, FID |
| 24 | Metric: độ phẳng |
| 25 | Bảng tổng quan (mục Slide 1 bên dưới) |
| 26 | Biểu đồ cột Bad₁₅ theo khoảng cách × camera (mục Slide 2) |
| 27 | Hình học: δ và θ + thẻ số liệu (mục Slide 3); đã gộp ý của slide 2 và 3 cũ |
| 28 | Dịch làn: lưới sai số gốc / bản đầu / đề xuất, đường Bad₁₅ theo mức dịch, bảng 54 góc nhìn (mục Slide 4) |
| 29 | Ảnh render dịch ±3 m + bảng ảnh và FID (mục Slide 5) |
| 30 | Tiêu đề phần Hạn chế |
| 31 | LPIPS: ảnh phóng to vân đường |
| 32 | Dịch làn đầu cảnh: 3 góc còn lỗi |
| 33 | Giả định và giới hạn đánh giá |
| 34–35 | Tiêu đề và nội dung Kết luận |
| 36 | Thank you |
| 37 | Phụ lục: ablation loss độ rộng và camera ảo (không có số trang) |

Trên slide, `r1` được gọi là "Bản đầu". Các PNG cũ `presentation/figs/res_depth.png`, `res_bad15_dist.png` và `res_flat.png` là của `r1` và không còn dùng trên deck.

---

## Slide 1. Tổng quan kết quả

**Tiêu đề:** Kết quả: sửa được mặt đường, kể cả khi dịch làn, giữ được PSNR

**Bảng tổng hợp, xếp ngang** (↓ thấp hơn tốt hơn, ↑ cao hơn tốt hơn).

| Mô hình | Bad₁₅ ↓ 0–10 / 10–20 / 20–40 m (%) | Bad₁₅ dịch làn ↓ (%) | R ↓ (cm) | θ ↓ (°) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID dịch làn 2 / 3 m ↓ | FID nâng camera 1 m ↓ | FID dịch / xoay xe ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| SplatAD gốc | 62,6 / 55,1 / 41,6 | 67,9 | 8,51 | 62,2 | 24,17 | 0,699 | **0,262** | 82,8 / 101,9 | 102,2 | **68,7 / 73,0** |
| Bản trước (`r1`) | 0,1 / 3,1 / 3,0 | 16,6 | **0,27** | 4,8 | 24,19 | **0,704** | 0,273 | **79,1 / 97,1** | **94,6** | 65,8 / 72,1 |
| **Đề xuất (`r13`)** | **0,1 / 2,8 / 2,9** | **7,8** | 0,33 | **4,6** | **24,20** | 0,703 | 0,277 | 82,4 / 98,9 | 99,4 | 69,8 / 73,2 |

Ghi chú dưới bảng (chữ nhỏ): *Bad₁₅: % pixel đường sai độ sâu >15%, trung bình camera trước, trái, phải. Bad₁₅ dịch làn: trung bình 54 góc nhìn (3 camera, dịch −3 đến +3 m). R, θ: trung vị trên pixel đường 1–30 m. PSNR, SSIM, LPIPS, FID: mọi ảnh eval của 6 camera.*

**Chữ trên slide:**
* **Độ sâu mặt đường:** lỗi rò gần như biến mất ở góc camera thật. Đo bằng điểm lidar thật, vùng 1–10 m sai từ 65,3% còn 0,1%.
* **Khi dịch làn:** trung bình 54 góc nhìn sai 67,9% (gốc) → 7,8%. Bản trước `r1` còn 16,6%.
* **Chất lượng ảnh:** PSNR, SSIM giữ nguyên, LPIPS xấu hơn (+0,015).
* **FID góc nhìn ngoại suy:** tốt hơn gốc khi dịch làn và nâng camera; ngang gốc khi dịch / xoay xe khác; kém `r1`.

**Dòng kết luận (cuối slide):**
* PSNR không giảm quá 0,3 dB: đạt. Bad₁₅ 0–10 m giảm ít nhất một nửa: đạt (62,6% → 0,1%). LPIPS tăng quá ngưỡng 0,01.

---

## Slide 2. Độ sâu mặt đường

**Tiêu đề:** Lỗi rò độ sâu mặt đường gần như biến mất

**Hình trên:** `res_depth.png` (dựng lại cho `r13`). Thay tạm: `server_results/lanecheck/figs/sheets/front_camera_s+0_k10.jpg`.
**Chú thích:** *Camera trước, frame eval. Mảng sáng trên mặt đường của SplatAD gốc là độ sâu bị kéo ra xa do lỗi rò.*

**Hình dưới:** `res_bad15_dist.png` (dựng lại với số `r13`, nguồn `server_results/lanecheck/diag/compare_full/compare.csv`; có sẵn bản tự sinh `compare_full/compare_bad_rate.png`).
**Chú thích:** *Bad₁₅ theo khoảng cách. Camera trước không nhìn thấy mặt đường trong 0–5 m.*

**Chữ trên slide (2–3 ý):**
* SplatAD gốc sai 28–88% số pixel đường, ở **mọi** khoảng cách, nặng nhất ở 5–10 m.
* Phương pháp đề xuất: 0–10 m còn **0,1%**, 10–40 m dưới 3% (gần như `r1`). Đo bằng điểm lidar thật (Pandar64, 1–10 m): 0,1%, như `r1`.
* Mặt đất ngoài đường (lidar thật, 1–10 m): 84,8% (gốc) → 14,1% (`r1`) → **4,7%**.

---

## Slide 3. Đường phẳng

**Tiêu đề:** Mặt đường render phẳng và nằm đúng hướng

**Hình:** `res_flat.png` (dựng lại cho `r13`).
**Chú thích:** *Camera trái, frame eval, vị trí camera thật. Cột trái: độ lệch bề mặt so với mặt đất thật (trắng = đúng, xanh = chìm, đỏ = nổi, đen = bị kéo quá xa). Cột phải: lệch pháp tuyến (tối = nằm áp theo mặt đường).*

**Số liệu (trung vị, 3 camera, 1–30 m):**

| | SplatAD gốc | Bản trước (`r1`) | Đề xuất (`r13`) |
|---|---|---|---|
| Độ gồ ghề R | 8,51 cm | **0,27 cm** | 0,33 cm |
| Lệch pháp tuyến θ | 62,2° | 4,8° | **4,6°** |
| Độ cao lệch mặt đất thật, p90, dịch 3 m | 672 cm | 21 cm | **9 cm** |

**Chữ trên slide:**
* SplatAD gốc: bề mặt lởm chởm, nhiều chỗ chìm sâu hoặc bị kéo ra xa; các Gaussian nằm nghiêng gần như ngẫu nhiên (62°).
* Đề xuất: bề mặt phẳng hơn khoảng 25 lần (8,5 → 0,33 cm), pháp tuyến lệch còn khoảng 5°.
* So với `r1`: ở vị trí thật hơi gồ ghề hơn (0,33 so với 0,27 cm); khi dịch 3 m thì bám mặt đất tốt hơn hẳn (độ cao lệch p90 9 so với 21 cm).

---

## Slide 4. Dịch làn

**Tiêu đề:** Dịch làn 3 m: độ sâu mặt đường vẫn đúng

**Hình:** `server_results/lanecheck/figs/strips/right_camera_k0_err.jpg`, `strips/left_camera_k0_err.jpg`.
- Hàng: gốc, `r1`, `r13`, `r9` (bỏ hàng `r9` nếu không nói tới ablation).
- Cột: dịch −3 đến +3 m.
- Màu: đỏ = báo xa, xanh = báo gần, trắng = đúng. Thanh màu: `figs/colorbar_err.png`.

**Số liệu (% pixel đường sai >15%, 4 frame đầu / các frame sau):**

| | SplatAD gốc | Bản trước (`r1`) | Đề xuất (`r13`) |
|---|---|---|---|
| Camera phải, dịch trái 3 m | 69,8 / 56,6 | 84,7 / 12,9 | **15,4 / 1,9** |
| Camera trái, dịch phải 3 m | 85,1 / 60,3 | 78,7 / 3,7 | **8,6 / 2,1** |
| Trung bình 54 góc nhìn | 67,9 | 16,6 | **7,8** |

**Chữ trên slide:**
* SplatAD gốc sai ở mọi góc, kể cả vị trí camera thật: lỗi rò, báo xa.
* Bản trước `r1` đúng ở vị trí thật nhưng **báo gần** khi camera nhìn chéo vào dải đường chưa thấy: Gaussian mặt đường quá rộng.
* Đề xuất: loss độ rộng thu nhỏ Gaussian, camera ảo giám sát độ sâu ngay ở góc dịch.

---

## Slide 5. Chất lượng ảnh và góc nhìn ngoại suy

**Tiêu đề:** PSNR giữ nguyên, LPIPS xấu hơn nhẹ

**Bảng trái, chất lượng ảnh (mọi ảnh eval, 6 camera):**

| | SplatAD gốc | Đề xuất (`r13`) |
|---|---|---|
| PSNR ↑ | 24,17 | **24,20** |
| SSIM ↑ | 0,699 | **0,703** |
| LPIPS ↓ | **0,262** | 0,277 |
| PSNR vùng đường ↑ | 28,18 | **28,51** |

**Bảng phải, FID ở góc nhìn ngoại suy (thấp hơn tốt hơn):**

| | SplatAD gốc | Đề xuất (`r13`) |
|---|---|---|
| Dịch làn 2 m | 82,8 | **82,4** |
| Dịch làn 3 m | 101,9 | **98,9** |
| Nâng camera 1 m | 102,2 | **99,4** |
| Dịch xe khác | **68,7** | 69,8 |
| Xoay xe khác | **73,0** | 73,2 |

**Chữ trên slide:**
* PSNR, SSIM gần như không đổi; PSNR vùng đường tăng 0,3 dB.
* LPIPS xấu hơn 0,015, chủ yếu ở vùng đường (đường mịn hơn).
* FID tốt hơn khi dịch làn 3 m (−3,0) và nâng camera (−2,8); ngang gốc ở dịch làn 2 m và khi dịch / xoay xe khác. Chênh lệch FID vài điểm chưa biết có ngoài dao động hay không.

---

## Slide 6. Thảo luận

**Tiêu đề:** Thảo luận và hạn chế

**Điểm mạnh:**
* Sửa đúng nguyên nhân: lỗi rò độ sâu được loại bỏ ở góc camera thật, và vẫn đúng khi dịch làn 3 m.
* PSNR, SSIM không đổi.
* Chỉ thay đổi lúc train: kiến trúc và cách render của SplatAD giữ nguyên.

**Hạn chế:**
* **LPIPS xấu hơn (+0,015)**, vượt ngưỡng 0,01 đặt trước.
* **Đầu cảnh khi dịch làn còn yếu:** 15% ở camera phải dịch trái 3 m; góc tệ nhất 80% (frame 1, dịch 2 m).
* **Chọn model sau khi xem kết quả**, một scene (084), mỗi model train một lần.
* **Siêu tham số chưa dò:** λ = 0,1, ngưỡng 3 mm và 10 cm, dải ±0,3 m, khoảng dịch camera ảo 0,5–2 m là lựa chọn ban đầu.

**Hướng tiếp theo:**
* Chạy thêm scene và nhiều seed.
* Mở rộng khoảng dịch của camera ảo để sửa đầu cảnh.
* Dò trọng số λ để giảm LPIPS.

---

## Câu hỏi có thể gặp

* **Đóng góp riêng của loss hình học là gì?** So với biến thể chỉ có loss độ sâu (e2): độ gồ ghề 0,45 → 0,27 cm, lệch pháp tuyến 52,9° → 4,8° (số của `r1`). Loss độ sâu đưa mặt đường về đúng chỗ; loss hình học làm nó phẳng và nằm đúng hướng.
* **Có bỏ loss độ sâu được không?** Biến thể chỉ có loss hình học (e3_nd) sai 91–96% ở 0–10 m, tệ hơn cả gốc. Loss độ sâu là thành phần bắt buộc.
* **Có cần cả loss độ rộng lẫn camera ảo không?** Có. Chỉ camera ảo (`r14`): camera phải dịch trái 3 m vẫn sai 89%. Chỉ loss độ rộng (`r6`): 38%. Cả hai, kèm loss độ rộng cho Gaussian dưới mặt đường (`r13`): 15%.
* **Sao camera ảo chỉ phạt báo xa?** Góc ảo không có ảnh thật nên không biết có vật che hay không. Báo gần có thể là vật thật (xe, cột), báo xa trên ô đường thì chắc chắn là tia lọt qua mặt đường.
* **Có thử thêm phạt Gaussian nằm sâu dưới mặt đường không?** Có (`r9`). Đầu cảnh tốt hơn (4%), nhưng một dải đường xa ở vài frame giữa cảnh sai gần 100%. Vì vậy không giữ.
* **D\* đánh giá có thiên vị không?** D\* đánh giá dựng chỉ từ lidar eval. So trực tiếp với điểm lidar thật (không qua bản đồ), Bad₁₅ vùng 1–10 m cũng giảm từ 65,3% xuống 0,1%.
* **Tốc độ render?** Mô hình đầu ra vẫn là SplatAD với cùng số Gaussian (5 triệu), cách render không đổi. Số FPS trong log không so được giữa các đợt chạy vì GPU dùng chung.

---

## Lời nói gợi ý (khoảng 2,5 phút)

Bảng này tóm tắt kết quả so với SplatAD gốc. Ở góc camera thật, SplatAD gốc sai độ sâu ở phần lớn pixel mặt đường gần xe. Đo bằng điểm lidar thật, vùng 1 đến 10 mét sai 65 phần trăm; phương pháp của em đưa về 0,1 phần trăm. Bề mặt mặt đường cũng phẳng hơn khoảng 25 lần, và các Gaussian nằm gần đúng hướng mặt đường, lệch khoảng 5 độ thay vì 62 độ.

Điểm mới là khi dịch làn. Bản trước của em đúng ở vị trí camera thật, nhưng khi dịch camera sang làn bên 3 mét, ở đầu cảnh nó báo mặt đường gần hơn thật ở khoảng 80 phần trăm số pixel. Nguyên nhân là các Gaussian mặt đường quá rộng: nhìn chéo thì tâm của chúng lệch về phía camera. Em thêm loss giới hạn độ rộng Gaussian, và một camera ảo dịch ngang lúc train để giám sát độ sâu ngay ở góc dịch. Trên 54 góc nhìn dịch làn, tỉ lệ sai trung bình giảm từ 17 xuống 8 phần trăm, còn SplatAD gốc là 68 phần trăm.

Chất lượng ảnh: PSNR và SSIM gần như giữ nguyên, LPIPS xấu hơn 0,015. FID tốt hơn gốc khi dịch làn 3 mét và nâng camera.

Hạn chế là đầu cảnh khi dịch làn vẫn còn khoảng 15 phần trăm pixel sai, LPIPS vượt ngưỡng em đặt trước, và em mới thử trên một scene, mỗi model một lần train. Đó là các hướng em sẽ làm tiếp.
