# Nội dung slide: Kết luận

Số liệu lấy từ `docs/10` (kết quả) và `docs/11` (hạn chế), PandaSet scene 084. Chương gồm 2 slide: Kết luận và Hướng phát triển.

Cập nhật 06/12/2026: model chốt là `r13` (`r1` + loss độ rộng Gaussian + camera ảo). Số hình học của `r13` lấy từ `lanecheck/diag.sh` (docs/03 Bảng 20).

---

## Slide 1. Kết luận

**Tiêu đề:** Kết luận

**Đoạn mở (2–3 câu):**
> SplatAD render ảnh đúng nhưng độ sâu mặt đường gần xe sai nặng, do mặt đường đều màu, lidar phủ thưa và có các điểm khởi tạo nằm dưới mặt đất. Khi dịch camera sang làn bên cạnh, lỗi này càng rõ. Đề tài đề xuất một cách huấn luyện mới cho SplatAD: giám sát độ sâu mặt đường theo tia camera (cả camera thật và camera ảo dịch ngang) và ràng buộc hình dạng Gaussian theo bản đồ độ cao dựng từ lidar, mà không thay đổi kiến trúc.

**Đóng góp:**
* **Độ sâu tham chiếu dày cho mặt đường:** giao điểm của tia camera với bản đồ độ cao lidar, chỉ áp cho pixel đường.
* **Loss hình học theo độ dốc thật:** loss độ dẹt và loss pháp tuyến, với pháp tuyến cục bộ lấy từ bản đồ độ cao.
* **Giới hạn độ rộng Gaussian mặt đường (10 cm):** Gaussian quá rộng làm độ sâu (tính theo tâm) lệch khi nhìn từ làn bên cạnh.
* **Giám sát độ sâu ở camera ảo:** đặt camera ảo dịch ngang 0,5–2 m, chỉ phạt khi độ sâu render xa hơn tham chiếu.
* **Khởi tạo sạch:** loại bỏ các điểm khởi tạo ngẫu nhiên nằm dưới mặt đất.
* **Bộ chỉ số đánh giá riêng cho mặt đường:** Bad₁₅ theo khoảng cách, độ gồ ghề R, độ lệch pháp tuyến θ, và Bad₁₅ khi dịch làn −3 đến +3 m.

**Kết quả chính (có thể làm 3 ô số lớn):**

| Lỗi độ sâu mặt đường 0–10 m | Lỗi độ sâu khi dịch làn (54 góc nhìn) | Độ gồ ghề bề mặt | Chất lượng ảnh |
|---|---|---|---|
| **62,6% → 0,1%** | **67,9% → 7,8%** | **8,5 cm → 0,33 cm** | PSNR giữ nguyên; FID tốt hơn khi dịch làn và nâng camera |

Ghi chú: đo bằng điểm lidar thật (1–10 m) cũng cho 65,3% → 0,1%. Nếu chỉ chọn 3 ô, bỏ ô độ gồ ghề.

**Dòng chốt (nổi bật, cuối slide):**
> Sửa được hình học mặt đường, kể cả khi dịch làn, mà vẫn giữ PSNR. Đánh đổi là LPIPS tăng (+0,015), vì mặt đường mịn hơn. Kết quả hiện mới kiểm chứng trên một scene.

---

## Slide 2. Hướng phát triển

**Tiêu đề:** Hướng phát triển

**Câu dẫn (1 dòng):** Mỗi hướng dưới đây nhắm vào một hạn chế đã nêu.

* **Mở rộng camera ảo** → *sửa đầu cảnh khi dịch làn.*
  Tăng khoảng dịch lên 3 m, lấy mẫu nhiều hơn ở đoạn đầu cảnh (ít ảnh train).
* **Dò trọng số loss hình học trên tập riêng** → *giảm mặt đường bị mịn quá (LPIPS).*
  Thử λ nhỏ hơn 0,1, giảm dần λ ở cuối quá trình train, hoặc nới giới hạn độ rộng 10 cm.
* **Mở rộng sang vỉa hè và nền đất, loại vùng chân xe bằng hộp 3D** → *mở rộng phạm vi và giảm sai số của mặt nạ.*
* **Thêm scene và seed** → *khẳng định các chênh lệch nhỏ.*
  Chạy lại `r13` với seed khác, thêm scene, trong đó có scene cần dịch làn sang phải.

---

## Slide 3 (tùy chọn). Cảm ơn

**Chữ trên slide:** Cảm ơn thầy cô và các bạn đã lắng nghe. Em xin nhận câu hỏi.

**Hình nền gợi ý:** cặp ảnh độ sâu SplatAD gốc và phương pháp đề xuất (`presentation/figs/res_depth.png` sau khi dựng lại cho `r13`; tạm dùng `server_results/lanecheck/figs/sheets/front_camera_s+0_k10.jpg`), để người nghe nhìn lại kết quả trong lúc hỏi đáp.

---

## Câu hỏi có thể gặp

* **Đóng góp quan trọng nhất là gì?** Loss độ sâu theo tia camera. Biến thể chỉ có loss hình học mà không có loss độ sâu vẫn sai 91–96% ở vùng 0–10 m, tệ hơn cả SplatAD gốc. Khi dịch làn thì cần thêm loss độ rộng và camera ảo: chỉ có loss độ sâu ở camera thật (`r1`) vẫn sai 16,6%.
* **Áp dụng được cho dữ liệu không có lidar không?** Chưa. Bản đồ độ cao cần lidar. Khi không có lidar, có thể thay bằng độ sâu đơn ảnh như D²GS, nhưng em chưa thử.
* **Hướng nào nên làm trước?** Thêm scene và seed, để khẳng định kết quả. Sau đó là mở rộng camera ảo cho đoạn đầu cảnh, vì đó là chỗ còn sai nhiều nhất khi dịch làn.

---

## Lời nói gợi ý (khoảng 1,5 phút)

Để kết luận, em xin tóm tắt lại. SplatAD render ảnh đúng nhưng độ sâu mặt đường gần xe lại sai nặng, và càng rõ khi dịch camera sang làn bên cạnh. Em đề xuất một cách huấn luyện mới: giám sát độ sâu mặt đường theo tia camera bằng bản đồ độ cao từ lidar, ở cả camera thật và camera ảo dịch ngang; ép Gaussian mặt đường nằm phẳng theo đúng độ dốc và không quá rộng; và bỏ các điểm khởi tạo nằm dưới mặt đất. Kiến trúc của SplatAD được giữ nguyên.

Kết quả là lỗi độ sâu mặt đường ở vùng gần xe giảm từ khoảng 63% xuống 0,1%, đo bằng điểm lidar thật cũng vậy. Khi dịch làn, lỗi trung bình giảm từ khoảng 68% xuống gần 8%. Mặt đường phẳng hơn khoảng 25 lần. PSNR giữ nguyên, ảnh khi dịch làn và nâng camera có FID tốt hơn. Đánh đổi là mặt đường mịn hơn, nên LPIPS tăng.

Về hướng phát triển, em sẽ thử thêm scene và seed để khẳng định kết quả, mở rộng camera ảo cho đoạn đầu cảnh, và dò lại trọng số để giữ được vân mặt đường.

Em xin cảm ơn thầy cô và các bạn đã lắng nghe.
