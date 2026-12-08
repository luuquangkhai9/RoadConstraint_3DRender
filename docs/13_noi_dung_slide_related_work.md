# Nội dung slide: Related Work

Nguồn: `docs/12_ghi_chu_related_work_da_kiem_tra.md`. Mọi thông tin dưới đây đã được đối chiếu với bản gốc trên arXiv. Không nhắc tới các bài nền (3DGS, NeuRAD, SplatAD).

Chương có 3 slide:
1. Hướng 1: ràng buộc hình học Gaussian mặt đường.
2. Hướng 2: giám sát độ sâu dày cho camera.
3. Vị trí của phương pháp đề xuất.

---

## Slide 1. Ràng buộc hình học Gaussian mặt đường

**Tiêu đề:** Hướng 1: ép Gaussian mặt đường nằm phẳng

**Câu dẫn (1 dòng):** Gaussian mặt đường không có ràng buộc hình học sẽ nằm sai chỗ, và lỗi lộ ra khi dịch camera sang làn khác.

**Bảng:**

| Phương pháp | Cách ràng buộc | Mặt đường hướng theo | Đánh giá |
|---|---|---|---|
| AutoSplat (ICRA 2025) | Loss phạt góc roll, pitch và độ dày | Phương thẳng đứng chung | FID khi dịch làn |
| HUGSIM (arXiv 2024) | Khoá cứng hướng xoay; phạt chênh lệch độ cao trong từng mảnh nhỏ | Phương thẳng đứng chung | KID ở góc ngoại suy |
| D²GS (NeurIPS 2025) | Kéo về độ cao trung bình; loss pháp tuyến + độ dẹt | Phương thẳng đứng chung | AbsRel toàn ảnh |
| DHGS (arXiv 2024) | SDF dựng từ lidar kéo Gaussian về bề mặt | Pháp tuyến cục bộ của SDF | FID góc nhìn tự do |
| ExtraGS (arXiv 2025) | Đặt cứng Gaussian lên bản đồ độ cao học từ ảnh; thêm ảnh giả từ mô hình sinh ở góc dịch làn | Độ dốc cục bộ của bản đồ độ cao | FID khi dịch làn 3 m, PSNR/SSIM vùng đường |

**Chữ trên slide (2 ý):**
* Ba trong năm phương pháp ép mặt đường về **phương thẳng đứng chung**, nên không theo được độ dốc của đường. DHGS và ExtraGS theo được dốc, nhưng phải học thêm một bề mặt (SDF hoặc bản đồ độ cao) bằng mạng riêng.
* **Không phương pháp nào giám sát độ sâu render theo tia camera**: chỉ ép hình dạng Gaussian, không kiểm tra tia camera dừng đúng ở mặt đường hay không.

---

## Slide 2. Giám sát độ sâu dày cho camera

**Tiêu đề:** Hướng 2: thay lidar thưa bằng độ sâu dày

**Câu dẫn (1 dòng):** Lidar chỉ phủ một phần nhỏ pixel, vùng sát xe gần như không có. Hướng này tạo độ sâu cho mọi pixel để giám sát camera.

**Hai cột so sánh:**

| | TCLC-GS (ECCV 2024) | D²GS (NeurIPS 2025) |
|---|---|---|
| Nguồn độ sâu | Gộp lidar, dựng mesh, ray-trace ra độ sâu dày | Mô hình độ sâu đơn ảnh (Marigold), tinh chỉnh trong lúc train |
| Áp cho | Toàn ảnh | Toàn ảnh, chỉ pixel đáng tin cậy |
| Kết quả độ sâu | AbsRel 0,42 → 0,03 so với 3DGS (Waymo) | AbsRel 0,198 → 0,131 so với OmniRe không lidar (Waymo) |
| Điểm yếu | Phải dựng mesh, chi phí lớn | Không dùng lidar; độ chính xác phụ thuộc mô hình đơn ảnh |

**Chữ trên slide (2 ý):**
* Độ sâu dày giảm mạnh lỗi độ sâu: với TCLC-GS, bỏ giám sát độ sâu thì AbsRel tăng từ 0,03 lên 0,37.
* Cả hai áp cho toàn ảnh và chỉ báo AbsRel trung bình toàn ảnh, nên **không cho biết riêng mặt đường gần xe** có đúng hay không.

---

## Slide 3. Vị trí của phương pháp đề xuất

**Tiêu đề:** Phương pháp đề xuất kết hợp cả hai hướng, dành riêng cho mặt đường

**Bảng so sánh** (✓ có, ✗ không):

| | Giám sát độ sâu dày | Ràng buộc hình dạng đường | Pháp tuyến cục bộ | Đo riêng hình học mặt đường |
|---|---|---|---|---|
| AutoSplat | ✗ | ✓ | ✗ | ✗ |
| HUGSIM | ✗ | ✓ | ✗ | ✗ |
| DHGS | ✗ | ✓ | ✓ | ✗ |
| ExtraGS | ✗ | ✓ | ✓ | ✗ |
| TCLC-GS | ✓ | ✗ | ✗ | ✗ |
| D²GS | ✓ | ✓ | ✗ | ✗ |
| **Đề xuất** | **✓** | **✓** | **✓** | **✓** |

**Ba điểm khác biệt (chữ trên slide):**
1. **Độ sâu tham chiếu nhẹ và đúng chỗ:** chỉ cần cắt tia camera với bản đồ độ cao dựng từ lidar, không phải dựng mesh, và chỉ áp cho pixel đường.
2. **Theo đúng độ dốc của đường:** pháp tuyến lấy từ bản đồ độ cao tại từng vị trí, không ép về phương thẳng đứng chung.
3. **Sửa một nguyên nhân riêng của SplatAD:** loại bỏ các điểm khởi tạo ngẫu nhiên nằm dưới mặt đất, giữ nguyên kiến trúc và cách render.

Ghi chú dưới bảng (chữ nhỏ): *"Đo riêng hình học mặt đường": các bài khác dùng FID/KID ở góc nhìn mới hoặc AbsRel toàn ảnh; phương pháp đề xuất đo Bad₁₅ theo khoảng cách, độ gồ ghề R và lệch pháp tuyến θ trên pixel đường.*

---

## Câu hỏi có thể gặp

* **Phương pháp này khác DHGS ở đâu?** DHGS cũng dùng bề mặt dựng từ lidar và pháp tuyến cục bộ, nhưng phải tách cảnh thành hai mô hình Gaussian và học thêm một mạng SDF, rồi ghép hai ảnh render. Em giữ nguyên SplatAD, dùng bản đồ độ cao thay cho SDF, và giám sát trực tiếp độ sâu theo tia camera chứ không chỉ kéo vị trí Gaussian.
* **ExtraGS cũng dùng bản đồ độ cao, vậy khác gì?** Bản đồ độ cao của ExtraGS do một MLP học từ ảnh, không có lidar và không có loss độ sâu; Gaussian đường bị đặt cứng lên mặt đó. Bản đồ độ cao của em dựng từ lidar và dùng để giám sát độ sâu render theo tia camera, Gaussian vẫn tự do và chỉ bị kéo bằng loss mềm. ExtraGS sửa góc dịch làn bằng ảnh giả từ mô hình sinh; em không dùng mô hình sinh. ExtraGS cũng chỉ đo bằng chỉ số ảnh.
* **Trọng số 0,1 lấy từ đâu?** Theo trọng số loss Road Node của D²GS (λ_road = 0,1). Em chưa dò lại trên dữ liệu của mình.
* **Sao không dùng độ sâu đơn ảnh như D²GS?** PandaSet có lidar, nên dùng lidar chính xác hơn và không cần thêm một mô hình độ sâu lớn. Độ sâu đơn ảnh là lựa chọn khi không có lidar.
* **Sao không khoá cứng hướng xoay như HUGSIM?** Khoá cứng thì Gaussian luôn nằm ngang, không theo được dốc. Em dùng loss mềm hướng về pháp tuyến của bản đồ độ cao.
* **Sao không so số trực tiếp với các bài này?** Mỗi bài dùng dữ liệu, cách chia tập và chỉ số khác nhau. Chỉ AutoSplat dùng PandaSet, nhưng không công bố code. Em so với SplatAD gốc train lại cùng điều kiện.
* **Pháp tuyến của Gaussian định nghĩa thế nào?** Theo PGSR (TVCG 2024): trục ngắn nhất, lật về phía camera. PGSR không phải bài cho lái xe (thử trên DTU, MipNeRF360, Tanks and Temples) nên em trích ở phần Phương pháp, không đưa vào Related Work.

---

## Lời nói gợi ý (khoảng 2 phút)

Các nghiên cứu liên quan đi theo hai hướng chính.

Hướng thứ nhất là ép Gaussian mặt đường nằm phẳng. AutoSplat phạt góc nghiêng và độ dày của Gaussian, HUGSIM khoá cứng hướng xoay, D²GS kéo cả mặt đường về một độ cao chung. Điểm chung là mặt đường bị ép về phương thẳng đứng, nên không theo được độ dốc. DHGS dùng một bề mặt SDF dựng từ lidar nên theo được dốc, nhưng phải tách cảnh thành hai mô hình. ExtraGS cũng theo được dốc nhờ một bản đồ độ cao học từ ảnh, và dùng thêm ảnh giả từ mô hình sinh cho góc dịch làn. Quan trọng hơn, các phương pháp này chỉ ép hình dạng Gaussian, mà không kiểm tra tia camera có dừng đúng ở mặt đường hay không.

Hướng thứ hai là tạo độ sâu dày để giám sát camera. TCLC-GS dựng mesh từ lidar rồi render ra độ sâu cho mọi pixel. D²GS thì không dùng lidar mà dùng mô hình độ sâu đơn ảnh. Cách này giảm lỗi độ sâu rất nhiều, nhưng áp cho toàn ảnh và chỉ báo lỗi trung bình, nên không biết riêng mặt đường gần xe ra sao.

Phương pháp của em kết hợp cả hai hướng nhưng dành riêng cho mặt đường. Độ sâu tham chiếu chỉ cần cắt tia camera với bản đồ độ cao, nhẹ hơn dựng mesh. Pháp tuyến lấy theo bản đồ độ cao nên đúng cả ở chỗ dốc. Ngoài ra em xử lý một nguyên nhân riêng của SplatAD là các điểm khởi tạo nằm dưới mặt đất, và đánh giá trực tiếp hình học mặt đường thay vì chỉ dùng chỉ số ảnh.
