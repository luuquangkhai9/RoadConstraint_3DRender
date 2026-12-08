# Nội dung slide: Hạn chế

Phương pháp đề xuất (`r13`, cập nhật 06/12/2026; bản trước là `r1`) so với SplatAD gốc (`base`), PandaSet scene 084.
Số liệu:
- `docs/03` mục 5.8–5.11 và mục 6;
- `server_results/lanecheck/eval/r13/nvs/nvs.json` (ảnh theo vùng, lidar thật);
- `server_results/lanecheck/out/`, `server_results/lanecheck/figs/index.csv` (dịch làn).

Hình:
- `presentation/figs/lim_texture.png` là của `r1`, cần dựng lại cho `r13` (`presentation/make_limit_figs.py`, cắt từ `docs/hinh_03/`).
- Hình dịch làn: `server_results/lanecheck/figs/strips/right_camera_k1_err.jpg`.

Chương gồm 3 slide, đi từ cụ thể đến tổng quát:
1. Mặt đường mịn quá, nên LPIPS xấu hơn.
2. Đầu cảnh khi dịch làn còn sai.
3. Giả định của phương pháp và phạm vi thí nghiệm.

---

## Slide 1. Mặt đường mịn quá

**Tiêu đề:** Hạn chế 1: mặt đường bị mịn quá, LPIPS xấu hơn

**Hình:** `lim_texture.png` (dựng lại cho `r13`)
**Chú thích:** *Camera trước, frame eval, góc nhìn gốc. Ô vàng: vùng phóng to.*

**Số liệu (có thể làm 3 ô số lớn):**

| | SplatAD gốc | Đề xuất |
|---|---|---|
| LPIPS toàn ảnh ↓ | **0,262** | 0,277 (+0,015) |
| dLPIPS vùng đường ↓ | **0,105** | 0,121 (+0,016) |
| dLPIPS ngoài đường ↓ | 0,1585 | **0,1580** (−0,0005) |

Ghi chú dưới bảng (chữ nhỏ): *dLPIPS vùng X: LPIPS của ảnh ghép, vùng X lấy từ render, phần còn lại lấy ảnh thật. 6 camera, mọi ảnh eval.*

**Chữ trên slide:**
* Toàn bộ phần LPIPS tăng nằm ở **mặt đường**; ngoài đường không đổi.
* Nhựa đường render mịn hơn. Ở bản trước `r1`: trên ô đường còn ít Gaussian hơn (0,67 so với 0,92 triệu) và mỗi Gaussian to hơn (cạnh trung vị 15,5 × 55,6 mm so với 12,3 × 41,3 mm). `r13` (đo bằng cách khác, lớp ±0,3 m quanh mặt đất, không lọc độ đục): cạnh dài trung vị 55 mm (`r1` 50, gốc 42), bề mặt gồ ghề R 0,33 cm so với 8,5 cm của gốc.
* Loss dẹt và pháp tuyến góp phần làm mịn: ở các cặp thí nghiệm chỉ khác loss này, dLPIPS đường đều tăng. Loss độ rộng và camera ảo làm LPIPS tăng thêm 0,004 (`r1` → `r13`).
* Chưa tách được: phần nào là mất vân thật, phần nào chỉ là mất các vệt hình kim (nhiễu) của SplatAD gốc mà LPIPS lại "thích".

---

## Slide 2. Đầu cảnh khi dịch làn

**Tiêu đề:** Hạn chế 2: đầu cảnh khi dịch làn vẫn còn sai

**Hình:** `server_results/lanecheck/figs/strips/right_camera_k1_err.jpg` (camera phải, frame eval 1, dịch −3 đến +3 m; hàng gốc / `r1` / `r13` / `r9`).
**Chú thích:** *Đỏ: báo xa hơn thật. Xanh: báo gần hơn thật. Trắng: đúng.*

**Chữ trên slide:**
* Trung bình 54 góc nhìn dịch làn, đề xuất chỉ sai **7,8%** (gốc 67,9%, bản trước 16,6%).
* Nhưng ở **4 frame đầu cảnh** vẫn còn sai: camera phải dịch trái 3 m **15,4%**, camera trái dịch phải 3 m **8,6%**. Góc tệ nhất: camera phải, frame 1, dịch trái 2 m, **80%** pixel đường sai.
* Đầu cảnh là đoạn ít ảnh train nhất. Camera ảo mới tập trong khoảng dịch 0,5–2 m.
* Thêm phạt Gaussian nằm sâu dưới mặt đường (`r9`) sửa được đầu cảnh (4,1%), nhưng làm một dải đường xa ở vài frame giữa cảnh sai gần 100%. Vì vậy không dùng.

**Ý nói thêm (không cần ghi lên slide):** dự đoán ở bản trước đã được kiểm tra: khi dịch sang phải, camera trái trở thành camera yếu của `r1` (78,7%), đối xứng với camera phải khi dịch trái.

---

## Slide 3. Giả định và phạm vi thí nghiệm

**Tiêu đề:** Hạn chế 3: giả định của phương pháp và phạm vi thí nghiệm

**Bố cục:** hai cột, mỗi cột 4 ý ngắn.

**Cột trái: Giả định của phương pháp**
* **Cần lidar và mặt nạ đường:** mặt nạ SegFormer sai, hoặc vùng không có lidar, sẽ cho độ sâu tham chiếu D\* sai. Chưa loại vùng chân xe bằng hộp 3D.
* **Mặt đường là một mặt độ cao:** mỗi vị trí (x, y) chỉ có một độ cao, nên chưa xử lý được cầu vượt, đường nhiều tầng. Ô 0,5 m và bước làm mượt làm mờ gờ vỉa hè.
* **Chỉ sửa mặt đường:** mặt đất ngoài đường (vỉa hè, cỏ) có cải thiện, còn 4,7% điểm lidar sai ở 1–10 m (gốc 85%, trên đường 0,1%). Vật trên mặt đất gần như không đổi (26% → 24,3%).
* **Siêu tham số chưa dò:** λ = 0,1, độ dày tối thiểu 3 mm, độ rộng tối đa 10 cm, dải mặt đường ±0,3 m, khoảng dịch camera ảo 0,5–2 m là giá trị chọn ban đầu.

**Cột phải: Phạm vi thí nghiệm**
* **Một scene, một seed:** cải thiện độ sâu (giảm hơn 60 lần) chắc chắn lớn hơn dao động ngẫu nhiên. Các chênh lệch nhỏ (PSNR vài phần mười dB, LPIPS, FID vài điểm, chênh lệch giữa các biến thể dịch làn) chưa được kiểm tra bằng seed khác.
* **Chọn model trên chính tập eval:** 20 biến thể được so trên cùng các frame eval. Model chốt được chọn sau khi xem kết quả, nên chênh lệch nhỏ có thể thiên về hướng tốt.
* **Chưa đạt đủ tiêu chí dừng đặt trước:** LPIPS tăng 0,015, vượt ngưỡng 0,01.
* **Một số phép đo chỉ có 2–3/6 camera:** Bad₁₅, độ phẳng R, θ đo camera trước, trái, phải; dịch làn đo kỹ ở camera trái, phải. Chưa so với số trong bảng của bài báo SplatAD (bài báo dùng nhiều scene).

**Dòng cuối (nổi bật):** Kết luận chính (sửa lỗi rò độ sâu mặt đường, kể cả khi dịch làn) đủ chắc; các kết luận về chênh lệch nhỏ cần thêm scene và seed.

---

## Câu hỏi có thể gặp

* **Slide kết quả nói đạt tiêu chí, sao ở đây lại nói chưa đạt?** Hai bộ tiêu chí khác nhau. Tiêu chí thành công đặt từ đầu (docs/02) chỉ gồm độ sâu 0–10 m giảm ít nhất một nửa và PSNR không giảm quá 0,3 dB. Bộ tiêu chí dừng của vòng cuối chặt hơn, có thêm LPIPS tăng không quá 0,01; phương pháp trượt ngưỡng này.
* **Sao không giảm λ để bớt mịn?** Có thể giúp LPIPS, nhưng chưa chạy. Nếu chạy thì cần tập đánh giá khác, để tránh chọn λ theo đúng tập đang báo cáo.
* **Sao không chọn `r9`, đầu cảnh tốt hơn?** Hai model gần nhau về trung bình (8,3% so với 7,8%). `r9` có lỗi sập gần 100% ở một dải đường của vài frame, `r13` thì không, lại ít thành phần hơn và train nhanh hơn. Em ưu tiên model không có lỗi sập.
* **FID dịch 3 m tốt hơn gốc, sao vẫn là hạn chế?** FID nhìn cả ảnh, còn Bad₁₅ chỉ nhìn pixel đường. Ảnh nhìn chung tốt hơn gốc, nhưng hình học mặt đường ở đầu cảnh thì chưa đúng hết.
* **Tốc độ render và thời gian train?** Không so được giữa các đợt chạy vì GPU dùng chung. Camera ảo thêm một lần render độ sâu nhỏ mỗi bước train; model đầu ra vẫn là SplatAD với cùng số Gaussian, render không đổi.

---

## Lời nói gợi ý (khoảng 2 phút)

Phương pháp của em vẫn còn một số hạn chế.

Thứ nhất, mặt đường bị mịn quá. LPIPS tăng 0,015, và toàn bộ phần tăng nằm ở mặt đường. Nếu phóng to, mặt đường của SplatAD gốc có nhiều vệt hình kim, còn của em thì mịn hơn và ít chi tiết vân hơn. Em chưa tách được phần nào là mất vân thật, phần nào chỉ là bỏ đi các vệt nhiễu.

Thứ hai, khi dịch làn, đầu cảnh vẫn còn sai. Trung bình trên 54 góc nhìn chỉ còn khoảng 8% pixel sai, nhưng ở bốn frame đầu, camera phải dịch trái 3 m còn sai 15%. Đây là đoạn có ít ảnh train nhất. Em đã thử thêm phạt Gaussian nằm sâu dưới mặt đường: đầu cảnh tốt hơn, nhưng lại sinh lỗi nặng ở chỗ khác, nên em không giữ.

Thứ ba là giả định và phạm vi. Phương pháp cần lidar và mặt nạ đường, coi mặt đường là một mặt độ cao nên chưa xử lý được cầu vượt, và chỉ sửa phần mặt đường. Về thí nghiệm, em mới chạy một scene, mỗi model một lần train, model chốt được chọn sau khi xem kết quả, và các siêu tham số chưa được dò.

Tóm lại, kết luận chính là sửa được lỗi rò độ sâu mặt đường, kể cả khi dịch làn, thì đủ chắc chắn. Còn các chênh lệch nhỏ thì cần thêm scene và seed để khẳng định.
