# Giám sát độ sâu dày và prior hình học cho mặt đường gần xe trong SplatAD

*Báo cáo thí nghiệm, PandaSet scene 084, điều kiện train như bài báo SplatAD (30001 bước, tối đa 5 triệu Gaussian). Cập nhật 30/11/2026: kết quả vòng cuối (`r1 r2 r2b r3 r4`), phép đo độc lập bằng điểm lidar thật, lidar do model render; chốt model `r1` và dừng thí nghiệm. Cập nhật 01/12/2026: thêm run bổ sung `r5` và phân tích dịch làn theo camera (mục 5.10); model chốt không đổi. Cập nhật 06/12/2026: vòng bổ sung sửa lỗi độ sâu khi dịch làn (`r6`–`r14`, mục 5.11); **model chốt đổi thành `r13`**; các phép đo hình học của `r13` (`lanecheck/diag.sh`) đã điền đủ. Bảng 1–6 là 5 model của đợt đầu; vòng cuối ở mục 5.8–5.9.*

---

## Tóm tắt

SplatAD render ảnh camera giống ảnh thật. Tuy vậy, **độ sâu** nó render cho mặt đường gần xe lại sai nặng: ở 45–77% pixel đường trong 0–10 m, độ sâu lệch hơn 15% so với thực tế, phần lớn là báo xa gấp nhiều lần. Chẩn đoán cho thấy nguyên nhân là *lớp mặt đường bị rò*: tia camera đi xuyên qua mặt đường, và màu đường được "mượn" từ Gaussian nằm dưới đất hoặc ở rất xa.

Chúng tôi đề xuất hai cải tiến, không sửa mã nguồn SplatAD:
- **E2:** giám sát độ sâu dày D\* cho mọi pixel mặt đường của camera (D\* tính từ bản đồ độ cao dựng bằng lidar, phủ cả vùng mù lidar), bỏ các điểm khởi tạo ngẫu nhiên nằm dưới đất, và không phạt độ đục của lớp mặt đường.
- **E3:** E2 cộng thêm prior hình học cho Gaussian mặt đường (dẹt, pháp tuyến theo mặt đường, neo mềm vào mặt đường) và điểm khởi tạo giả ở chỗ đường mà lidar không phủ.

Trên các frame eval mà model **chưa thấy khi train**, E2 và E3 giảm tỉ lệ pixel đường sai độ sâu ở 0–10 m **từ 45–77% xuống 0,1–1,1%**. Đo lại bằng **điểm lidar thật** (gồm lidar PandarGT không dùng khi train) cho cùng kết luận. Ablation `e3_nd` (E3 bỏ loss độ sâu) **tệ hơn cả gốc** (91–96% pixel sai): giám sát độ sâu trên tia camera là thành phần quyết định, prior hình học một mình không đủ.

E2 và E3 có cái giá: PSNR giảm 0,2–0,3 dB, LPIPS tăng khoảng 0,02. Vòng cuối tìm ra nguyên nhân chính: việc **không phạt độ đục** lớp sát mặt đất hút ngân sách Gaussian khỏi nhà, cây, xe. Bỏ thay đổi này cho model chốt **`r1` = loss độ sâu D\* + bỏ init dưới đất + loss pháp tuyến + loss dẹt, phạt độ đục như gốc**:

| | base | r1 |
|---|---|---|
| Pixel đường sai độ sâu >15%, 0–10 m, 3 camera | 45–77% | **0,0–0,2%** |
| Trọng số của tia nằm sau mặt đường, 1–10 m | 18,7% | **1,3%** |
| Lệch pháp tuyến bề mặt render, trung vị | 62° | **4,8°** |
| PSNR / PSNR vùng đường (dB) | 24,17 / 28,18 | 24,19 / **28,52** |
| LPIPS | **0,262** | 0,273 |
| FID dịch làn 2 m / 3 m | 82,8 / 101,9 | **79,1 / 97,1** |
| Lidar do model render, sai số độ sâu kỳ vọng, trung vị (L2) | 0,0241 | **0,0191** |

`r1` **không đạt đủ** tiêu chí dừng đặt trước: LPIPS tăng 0,0110, ngưỡng là 0,01. Phần tăng nằm hết ở mặt đường, vì đường bị mịn quá. Không run nào khác đạt đủ, nên vòng thí nghiệm theo kế hoạch dừng ở đây. Điểm yếu còn lại là dịch làn 3 m ở right_camera (20% pixel sai); run bổ sung `r5` (`r1` + điểm giả + neo) **không** sửa được và không thay `r1` (mục 5.10). Mọi số liệu thuộc **1 scene, 1 seed**.

**Vòng bổ sung: dịch làn (mục 5.11).** Đo trực tiếp cho thấy lỗi dịch làn của `r1` nằm ở 4 frame đầu cảnh và là lỗi **báo gần**. Nguyên nhân: Gaussian mặt đường quá rộng, mà độ sâu SplatAD lấy theo tâm Gaussian; khi nhìn ngang từ gần, tâm trung bình lệch về phía camera. Sửa nó lại để lộ lỗi rò bên dưới. Model chốt mới **`r13` = `r1` + loss độ rộng Gaussian (cả Gaussian dưới mặt đường) + giám sát độ sâu ở camera ảo dịch ngang 0,5–2 m**. Ablation 7 run cho thấy cần đủ cả ba thành phần.

| | base | r1 | **r13** |
|---|---|---|---|
| Pixel đường sai >15%, dịch làn 3 m, 4 frame đầu: right_camera dịch trái / left_camera dịch phải | 70 / 85% | 85 / 79% | **15 / 9%** |
| Như trên, trung bình 54 góc nhìn (3 camera, dịch −3 đến +3 m) | 68% | 17% | **8%** |
| Pixel đường sai >15%, 0–10 m, tư thế thật (trung bình front, left, right) | 62,6% | 0,1% | **0,1%** |
| Lồi lõm R / lệch pháp tuyến θ bề mặt render, tư thế thật | 8,5 cm / 62° | **0,27 cm** / 4,8° | 0,33 cm / **4,6°** |
| Độ cao bề mặt render lệch mặt đất thật, p90, dịch 3 m | 672 cm | 21 cm | **9 cm** |
| Điểm lidar thật, mặt đất ngoài đường 1–10 m, sai >15% | 85% | 14% | **5%** |
| PSNR / PSNR vùng đường (dB) | 24,17 / 28,18 | 24,19 / **28,52** | **24,20** / 28,51 |
| LPIPS | **0,262** | 0,273 | 0,277 |
| FID dịch làn 2 m / 3 m | 82,8 / 101,9 | **79,1 / 97,1** | 82,4 / 98,9 |

Ở tư thế camera thật, `r13` giữ nguyên độ sâu của `r1` (0,1% pixel sai ở 0–10 m) và pháp tuyến, nhưng bề mặt hơi gồ ghề hơn (R 0,33 so với 0,27 cm). Khi dịch 3 m, bề mặt của `r13` bám mặt đất tốt hơn hẳn (độ cao lệch p90 9 so với 21 cm). `r13` cũng **không đạt** ngưỡng LPIPS (+0,0148, kém `r1`), và được chọn **sau khi đã xem kết quả** trên cùng tập eval. Ở đầu cảnh nó vẫn kém `r9` (thêm phạt Gaussian sâu dưới mặt đường): 15% so với 4%. Nhưng `r9` sai gần 100% ở một dải đường xa của vài frame sau, lỗi mà `r13` không có.

> **Nói đơn giản:** ảnh đẹp chưa chắc 3D đúng. Mặt đường trong SplatAD gốc giống một tấm kính có vẽ hình nhựa đường: nhìn thì đúng, nhưng "đo khoảng cách" thì xuyên qua. Cho model biết mặt đường cách camera bao xa là đủ sửa gần hết lỗi. Bảo thêm Gaussian nằm phẳng thì bề mặt cũng phẳng. Còn việc miễn cho mặt đường khỏi hình phạt làm mờ hoá ra không cần, và lại lấy mất Gaussian của phần còn lại trong ảnh.

---

## 1. Giới thiệu

Mô phỏng cảm biến cho xe tự lái cần cả **ảnh** lẫn **hình học** đúng: render từ góc nhìn mới (đổi làn, đổi độ cao camera), giả lập lidar, hay dùng độ sâu cho các tác vụ phía sau. SplatAD [1] là phương pháp 3D Gaussian Splatting đầu tiên render được cả camera lẫn lidar cho cảnh lái xe động, đạt chất lượng ảnh cao trên PandaSet.

Khi xem bản đồ độ sâu SplatAD render cho scene 084, chúng tôi thấy mặt đường gần xe xuất hiện **mảng sáng**: độ sâu 100–200 m ở chỗ thực tế chỉ cách 3–8 m. Lỗi này không thấy trên ảnh RGB, nên các metric ảnh (PSNR/SSIM/LPIPS) không phát hiện ra.

Đóng góp của báo cáo:
1. **Chẩn đoán định lượng** nguyên nhân lỗi, với ground truth độ sâu độc lập dựng từ lidar của frame eval (mục 2).
2. **Hai cải tiến** gắn thẳng vào SplatAD bằng cách vá model ngay trong tiến trình train, không đổi định dạng checkpoint: E2 (giám sát độ sâu dày) và E3 (prior hình học mặt đường) (mục 3).
3. **Đánh giá trong cùng điều kiện train với bài báo**, có ablation bỏ loss độ sâu, bỏ điểm giả + neo, và một vòng cuối tách riêng phạm vi phạt độ đục (mục 4–5).
4. **Tách nguyên nhân làm ảnh kém đi** và một cấu hình gọn hơn E3 (`r1`) giữ được chất lượng ảnh của bản gốc, trừ LPIPS (mục 5.8).
5. **Chẩn đoán và sửa lỗi độ sâu khi dịch làn** bằng loss độ rộng Gaussian và giám sát độ sâu ở camera ảo, kèm ablation từng thành phần (`r13`, mục 5.11).

---

## 2. Bối cảnh: vì sao mặt đường gần xe bị sai độ sâu

SplatAD biểu diễn cảnh bằng hàng triệu Gaussian 3D và học từ hai nguồn: **ảnh camera** (loss L1 + SSIM) và **lidar** (loss độ sâu dọc tia lidar). Độ sâu camera được render bằng công thức *expected depth*: ED = Σwᵢzᵢ / Σwᵢ, với wᵢ là trọng số đóng góp của Gaussian i lên pixel.

Chẩn đoán trên model gốc (`diag/base/verdict.md`) cho thấy:

| Quan sát (front_camera, 0–10 m) | Giá trị | Ý nghĩa |
|---|---|---|
| Pixel đường có ED sai >15% | 45% | Lỗi phổ biến |
| Pixel đường có ED ≥ 1,5× độ sâu thật ("mảng sáng") | 30% | Hầu hết lỗi là **báo xa** |
| Độ đục tích luỹ < 0,5 ("thủng") | 0% | Ảnh không bị thủng, vẫn đục hoàn toàn |
| Tắt Gaussian dưới đất | pixel sai 45% → 83% | Trọng số dồn sang Gaussian **còn xa hơn**: mặt đường bị rò |

Các nguyên nhân (chi tiết trong [docs/02](02_de_xuat_cai_tien_splatad_mat_duong.md)):

- **A. Không có giám sát độ sâu trên tia camera.** Loss lidar chỉ tác động dọc tia lidar. Vùng sát xe (lidar không quét tới) và khoảng trống giữa các vòng quét hoàn toàn không bị ràng buộc.
- **B. Mơ hồ hình học.** Nhựa đường đều màu, xe chạy thẳng. Loss ảnh không phân biệt được màu đến từ Gaussian trên mặt đường hay từ Gaussian xa hơn trên cùng tia.
- **B'. Khởi tạo đưa Gaussian xuống dưới đất.** Code thêm 300 nghìn điểm ngẫu nhiên trong hộp cảnh (z từ −25 đến 25 m), khoảng một nửa nằm dưới mặt đất. Lidar không phạt chúng vì chúng nằm *sau* bề mặt.
- **B''. Regularizer độ đục của MCMC** đẩy độ đục xuống ở mọi nơi, kể cả mặt đường.

> **Nói đơn giản:** trong vùng mù, model chỉ cần "vẽ ra" màu nhựa đường cho đúng, còn màu đó đặt ở độ sâu nào cũng được. Nó chọn những cách rẻ nhất, và đó không phải là một mặt đường thật.

---

## 3. Phương pháp

Cả hai cải tiến được cài trong [`splatad_tools/splatad_e2.py`](../splatad_tools/splatad_e2.py). Script vá lớp `SplatADModel` / `SplatADPipeline` trong tiến trình rồi gọi đúng lệnh train gốc của neurad-studio. Mỗi thành phần bật hoặc tắt được riêng, và checkpoint ra có định dạng giống hệt SplatAD gốc.

### 3.1 Dữ liệu dùng chung: bản đồ độ cao mặt đất và mask đường

- **Bản đồ độ cao h(x, y)** với ô 0,5 m, dựng bằng cách gộp các điểm lidar của **frame train** và lấy phân vị thấp trong mỗi ô. Scene 084: 3,34 triệu điểm, 65 462 ô sau khi lọc. Mặt đường **không** phẳng: nếu xấp xỉ cả đường bằng một mặt phẳng thì sai trung vị 10 cm, p90 24 cm. Vì thế cần bản đồ độ cao thay vì một mặt phẳng.
- **Mask đường** do SegFormer (Cityscapes) tạo cho mọi ảnh camera ([`road_masks.py`](../splatad_tools/road_masks.py)), giữ pixel có độ tin cậy ≥ 0,7.

![Segment map](../../server_results/paper_084/01_segment_map/front_camera_00.jpg)
*Hình 1. Ảnh gốc | segment map SegFormer | mask đường được dùng (front_camera, frame 0).*

### 3.2 E2: giám sát độ sâu dày + sửa khởi tạo + không phạt độ đục mặt đường

1. **Độ sâu thật D\*** của mỗi pixel đường là điểm tia camera cắt bản đồ độ cao. Nó có giá trị **cả ở vùng mù lidar**, vì bản đồ được gộp từ nhiều frame. Loss camera:

   L_depth = λ · mean_{pixel đường} | log ED − log D\* |,  λ = 0,1, bật từ bước 1000 và tăng tuyến tính tới đủ λ ở bước 2000.

   Đạo hàm của ED theo trọng số Gaussian i tỉ lệ với (zᵢ − ED). Vì vậy loss này **phạt trực tiếp phần trọng số rơi ra sau mặt đường**, tức là thứ tạo ra mảng sáng.
2. **Bỏ điểm khởi tạo dưới đất:** loại các `close_points` ngẫu nhiên nằm dưới mặt đất hơn 0,5 m (scene 084: bỏ 139 060 điểm).
3. **Không phạt độ đục lớp mặt đường:** Gaussian có tâm cách mặt đất ≤ 0,3 m được miễn `mcmc_opacity_reg`, để lớp mặt đường được phép đục hẳn. *Vòng cuối cho thấy thay đổi này không cần và gây hại cho ảnh (mục 5.8); `r1` và model chốt cuối `r13` đều bỏ nó.*

### 3.3 E3: prior hình học cho Gaussian mặt đường

E3 giữ nguyên E2 và thêm 4 thành phần, áp lên **Gaussian mặt đường**: Gaussian tĩnh nằm trên ô đường và cách mặt đất ≤ 0,3 m.

| # | Thành phần | Công thức | Mục đích |
|---|---|---|---|
| 4 | **Ô đường + điểm khởi tạo giả** | Tia qua pixel mask đường "bỏ phiếu" cho ô bản đồ nó cắt. Ô đường chưa có điểm lidar nào thì được rải 4 điểm trên mặt đất, màu lấy từ ảnh | Phủ vùng lidar không tới. Tổng số điểm giả không vượt số điểm đã bỏ ở E2 |
| 5 | **Dẹt** | mean ReLU(log s_min − log 3 mm) | Trục mỏng nhất của Gaussian ≤ 3 mm (không ép về 0) |
| 6 | **Pháp tuyến** | mean (1 − \|nᵢ · n_road(xᵢ)\|) | Mặt Gaussian song song mặt đường; n_road tính từ độ dốc bản đồ |
| 7 | **Neo mềm** | mean Huber((zᵢ − h(xᵢ, yᵢ))·n_z / δ),  δ = 3 cm | Kéo Gaussian về mặt đường theo phương pháp tuyến. Vẫn trượt tự do *trong* mặt đường, không đóng băng vị trí |

Mỗi loss có λ = 0,1 và dùng cùng lịch bật như loss độ sâu. Scene 084 có 23 610 ô đường (5 902 m²). 97,1% số ô đã có lidar thật, nên chỉ cần 2 694 điểm giả ở 675 ô.

> **Nói đơn giản:** E2 nói cho model biết *mặt đường ở đâu theo góc nhìn camera*. E3 nói thêm *Gaussian mặt đường phải trông thế nào*: mỏng như tờ giấy, nằm ngang theo mặt đường, và sát mặt đường.

### 3.4 Vòng bổ sung: sửa độ sâu khi dịch làn

Thiết kế sau khi đã chẩn đoán lỗi dịch làn của `r1` (mục 5.11). Mọi thành phần cộng thêm vào `r1`; λ = 0,1 và cùng lịch bật như loss độ sâu.

| # | Thành phần | Công thức | Mục đích |
|---|---|---|---|
| (1) | **Loss độ rộng** | mean ReLU(log s − log 10 cm) trên **2 trục lớn** của Gaussian mặt đường (±0,3 m) | Loss dẹt chỉ giới hạn trục nhỏ. Gaussian rộng làm tâm trung bình trên tia lệch về phía camera, nên độ sâu báo gần |
| (2) | **Độ rộng cả dưới mặt đường** | như (1), áp cho mọi Gaussian trên ô đường có tâm thấp hơn +0,3 m | Sau (1), Gaussian rộng dồn xuống dưới dải ±0,3 m, ngoài tầm của (1) |
| (3) | **Phạt Gaussian sâu dưới mặt đường** | phạt độ đục của Gaussian trên ô đường có tâm sâu hơn 5 cm dưới mặt đất | Xoá "lớp đỡ" dưới mặt đường. Không có trong `r13` (mục 5.11) |
| (4) | **Camera ảo** | Mỗi bước, dịch camera train vừa dùng sang ngang ±U(0,5; 2) m, render độ sâu phần tĩnh ở 1/4 độ phân giải. Trên pixel có tia cắt ô đường (D\* ≤ 30 m): mean ReLU(log ED − log 1,05·D\*) | Giám sát độ sâu ở góc nhìn chưa có ảnh. **Một phía**: chỉ phạt báo xa, vì màu ở góc ảo không có ground truth |

D\* ở camera ảo tính như E2: tia cắt bản đồ độ cao. Camera ảo không cần ảnh thật, chỉ cần bản đồ độ cao và ô đường.

> **Nói đơn giản:** (1) và (2) buộc Gaussian mặt đường nhỏ lại, để "bề mặt" nằm đúng chỗ khi nhìn chéo từ làn bên. (4) cho model tập nhìn từ làn bên ngay lúc train, chỉ với độ sâu, không cần ảnh.

---

## 4. Thiết lập thí nghiệm

### 4.1 Dữ liệu và cách chia

- **PandaSet scene 084**: khoảng 8 giây, 6 camera và lidar 360°, đường phố nhiều làn, có dải phân cách.
- **Chia train/eval như SplatAD/NeuRAD:** với mỗi cảm biến, một nửa số frame rải đều theo thời gian dùng để train, nửa còn lại để eval (`train_split_fraction = 0,5`). Mọi số liệu trong báo cáo là **tổng hợp góc nhìn mới** trên frame eval mà model chưa thấy.
- **Ground truth độ sâu khi đánh giá** dựng bằng cùng phương pháp nhưng **chỉ từ lidar của frame eval**, độc lập với dữ liệu train. Kiểm tra độ tin cậy: so với điểm lidar thật trên pixel đường, D\* sai tương đối trung vị 0,3–1,4% tuỳ camera và khoảng cách.

### 4.2 Điều kiện train (giống bài báo SplatAD)

| Thiết lập | Giá trị |
|---|---|
| Số bước | 30 001 |
| Densification | MCMC, tối đa 5 000 000 Gaussian (mọi model đều chạm trần) |
| Độ phân giải, learning rate, quỹ đạo actor | Mặc định của code gốc (tăng độ phân giải dần, warm-up 2 500 bước) |
| Camera, actor | 6 camera; người đi bộ không mô hình như actor (`include_deformable_actors=False`, mặc định của code gốc) |
| Code | neurad-studio `0d14d8e`, splatad `6e31ad7` |
| Phần cứng | RTX 6000 Ada 48 GB, mỗi model 1 GPU |

### 4.3 Các model so sánh

| Model | Loss độ sâu D\* | Bỏ init dưới đất | Không phạt độ đục mặt đường | Prior hình học E3 |
|---|---|---|---|---|
| `base` (SplatAD gốc, train lại cùng điều kiện) | | | | |
| `e2` | ✓ | ✓ | ✓ | |
| `e3` | ✓ | ✓ | ✓ | ✓ |
| `e3_nd` (ablation) | | ✓ | ✓ | ✓ |
| `e2nf` (ablation) | ✓ | ✓ | ✓ | chỉ pháp tuyến + dẹt (không điểm giả, không neo) |
| **`r1`** (vòng cuối, model chốt đến 01/12; nền của vòng bổ sung) | ✓ | ✓ | | chỉ pháp tuyến + dẹt |
| `r2` (vòng cuối) | ✓ | ✓ | chỉ trên ô đường | chỉ pháp tuyến + dẹt |
| `r2b` (vòng cuối) | ✓ | ✓ | chỉ trên ô đường | |
| `r3` (vòng cuối) | ✓ | ✓ | chỉ trên ô đường | như `r2`, MCMC tới bước 25000 (gốc: 15000) |
| `r4` (vòng cuối, đối chứng của `r3`) | | | | base, MCMC tới bước 25000 |
| `r5` (bổ sung, sau khi đã dừng) | ✓ | ✓ | | ✓ (đủ E3: như `e3` nhưng vẫn phạt độ đục) |

**Vòng bổ sung dịch làn** (mục 5.11): mọi run là `r1` cộng thêm một số trong 4 thành phần, chạy bằng bản mã `road_geometry/`. **`r13` là model chốt.**

| Model | (1) Loss độ rộng | (2) Loss độ rộng cả dưới mặt đường | (3) Phạt độ đục Gaussian sâu dưới mặt đường | (4) Camera ảo |
|---|---|---|---|---|
| `r6` | ✓ | | | |
| `r7` | ✓ (+ neo) | | | |
| `r8` | ✓ | ✓ | ✓ | |
| `r9` | ✓ | ✓ | ✓ | ✓ |
| `r12` | ✓ | | | ✓ |
| **`r13`** | ✓ | ✓ | | ✓ |
| `r14` | | | | ✓ |

### 4.4 Metric

- **Độ sâu mặt đường** (front, left, right camera; theo khoảng cách 0–5, 5–10, 10–20, 20–40 m):
  - *pixel sai >15%*: \|ED − D\*\| / D\* > 0,15;
  - *mảng sáng*: ED ≥ 1,5·D\*.
- **Hình học Gaussian:** số Gaussian dưới đất, độ dày, độ lệch pháp tuyến, khoảng cách tới mặt đường, độ đục của lớp mặt đường.
- **Độ phẳng của bề mặt render** ([`road_flatness.py`](../splatad_tools/road_flatness.py)), ở vị trí gốc và khi dịch làn 1–3 m: độ cao lệch mặt đất thật (cm), lồi lõm giữa hai pixel kề nhau (cm), lệch pháp tuyến (°), tỉ lệ pixel sai độ sâu >15%. Chỉ tính Gaussian tĩnh.
- **Độ rò:** tỉ lệ pixel sai khi **tắt** các Gaussian nằm dưới đất hơn 0,5 m, và phần độ đục chúng đóng góp.
- **Chất lượng ảnh** trên mọi ảnh eval của 6 camera: PSNR, SSIM, LPIPS.
- **So cặp theo frame:** hiệu PSNR giữa hai model trên cùng ảnh, kèm khoảng tin cậy 95% (block bootstrap theo thời gian, khối 5 frame). Làm trên clip ở nửa độ phân giải, chỉ có base, E2, E3, nên số tuyệt đối cao hơn Bảng 4. Khoảng này chỉ phản ánh dao động giữa các frame, không gồm dao động do seed.
- **Góc nhìn ngoại suy** (dịch làn 2–3 m, nâng camera 1 m, dịch hoặc xoay xe): không có ảnh thật, nên đo **FID**.
- **Phép đo bổ sung** ([`nvs_check.py`](../splatad_tools/nvs_check.py), 6 camera, mục 5.9): độ sâu so với **điểm lidar thật** (không qua bản đồ độ cao), chỉ số ảnh tách vùng đường và ngoài đường, phần trọng số của tia nằm sau mặt đường, lidar do model render. `dLPIPS` của một vùng là LPIPS của ảnh ghép: vùng đó lấy từ render, phần còn lại lấy ảnh thật.
- **Tiêu chí thành công** (đặt trước khi chạy, [docs/02](02_de_xuat_cai_tien_splatad_mat_duong.md) mục 5): tỉ lệ pixel sai 0–10 m giảm ít nhất một nửa, và PSNR không giảm quá 0,3 dB.

---

## 5. Kết quả

### 5.1 Độ sâu mặt đường: lỗi gần như biến mất

**Bảng 1.** Mặt đường 0–10 m trên frame eval. Thấp hơn là tốt hơn.

| Camera | Pixel sai >15%: base | e2 | e2nf | e3 | e3_nd | Mảng sáng: base | e2 | e2nf | e3 | e3_nd |
|---|---|---|---|---|---|---|---|---|---|---|
| front | 45,0% | 0,2% | **0,1%** | 0,3% | 95,6% | 30,4% | **0,0%** | **0,0%** | **0,0%** | 92,8% |
| left | 76,9% | 0,2% | **0,1%** | **0,1%** | 91,1% | 66,4% | **0,0%** | **0,0%** | **0,0%** | 85,7% |
| right | 65,8% | 1,1% | **0,3%** | **0,3%** | 96,2% | 53,5% | **0,0%** | **0,0%** | **0,0%** | 94,0% |

Trên clip đủ 6 camera (trung bình theo ảnh eval, đường 0,5–40 m), tỉ lệ sai >15% là 57,5% (base), 0,6% (E2), 0,4% (E3); AbsRel là 404%, 1,7%, 2,0% ([clips/README.md](../../server_results/paper_084/clips/README.md)). Clip chỉ có base, E2, E3.

**Bảng 2.** Pixel đường sai >15% theo khoảng cách.

| Camera | Khoảng cách | base | e2 | e2nf | e3 | e3_nd |
|---|---|---|---|---|---|---|
| front | 5–10 m | 45,0% | 0,2% | 0,1% | 0,3% | 95,6% |
| front | 10–20 m | 28,4% | 0,0% | 0,0% | 0,0% | 92,6% |
| front | 20–40 m | 27,5% | 0,6% | 0,7% | 0,6% | 62,9% |
| left | 0–5 m | 68,8% | 0,1% | 0,0% | 0,0% | 96,0% |
| left | 5–10 m | 87,7% | 0,3% | 0,3% | 0,2% | 84,4% |
| left | 10–20 m | 69,5% | 0,5% | 0,6% | 0,6% | 74,0% |
| left | 20–40 m | 48,5% | 2,7% | 2,8% | 3,3% | 46,8% |
| right | 0–5 m | 54,5% | 1,3% | 0,3% | **0,2%** | 97,1% |
| right | 5–10 m | 83,6% | 0,7% | 0,4% | 0,3% | 94,8% |
| right | 10–20 m | 67,3% | 8,4% | 8,9% | 8,7% | 66,3% |
| right | 20–40 m | 48,8% | 5,2% | 6,0% | 5,9% | 42,1% |

(front_camera không có pixel đường trong 0–5 m.)

![Tỉ lệ pixel sai theo khoảng cách](hinh_03/hinh2_sai_theo_khoang_cach.png)
*Hình 2. Hàng trên: tỉ lệ pixel đường sai >15%. Hàng dưới: tỉ lệ mảng sáng (báo xa ≥ 1,5×). Xám: base, xanh dương: e2, đỏ: e3, xanh lá: e3_nd, tím: e2nf.*

![So sánh render](../../server_results/paper_084/visuals/06_compare/front_camera_compare_frame020.png)
*Hình 3. front_camera, frame eval 20. Cột: ảnh thật / D\*, base, e2, e3. Hàng 1: ảnh render. Hàng 2: độ sâu (D\* chỉ có trên pixel đường). Hàng 3: dịch sang làn bên 2 m. Mảng sáng (vàng) trên mặt đường của base biến mất ở e2 và e3; độ sâu mặt đường của e2/e3 tăng đều theo khoảng cách như D\*.*

**Nhận xét:**
- E2, E2nf và E3 **đạt tiêu chí độ sâu** trên cả 3 camera: lỗi không chỉ giảm một nửa mà giảm ít nhất 60 lần, và mảng sáng biến mất.
- Lỗi còn lại tập trung ở right_camera 10–40 m (5–9%), và **gần như bằng nhau ở cả ba model**. Nhiều khả năng đây là lỗi của phép đo: cây và xe che mặt đường, mask và bản đồ độ cao kém chính xác. Ảnh độ phẳng của right_camera (`diag/<model>/flat/`) cho thấy vật che như vậy. Chưa kiểm chứng.
- Ở right 0–5 m (sát xe nhất), E3 giảm 1,3% xuống 0,2%. Nhưng E2nf **không có điểm khởi tạo giả** cũng đạt 0,3%, nên phần cải thiện này **không thể quy cho điểm giả**.

### 5.2 Hình học: từng Gaussian và bề mặt render

**Bảng 3.** Gaussian ở lớp sát mặt đất (±0,3 m) và Gaussian mặt đường (trên ô đường của E3).

| | base | e2 | e2nf | e3 | e3_nd |
|---|---|---|---|---|---|
| Gaussian dưới đất > 0,5 m | 66 019 | 18 999 | 17 943 | 18 092 | 15 690 |
| Lớp sát đất: số Gaussian | 1,75 tr | 3,16 tr | 3,20 tr | 3,19 tr | 3,13 tr |
| Lớp sát đất: độ đục trung vị | 0,22 | 1,00 | 1,00 | 1,00 | 1,00 |
| Mặt đường: độ dày trung vị | 2,3 mm | 1,2 mm | 1,1 mm\* | 1,0 mm | 1,3 mm\* |
| Mặt đường: lệch pháp tuyến **từng Gaussian**, trung vị | 61,4° | 63,3° | 1,3°\* | 1,2° | 1,0°\* |
| Mặt đường: cách mặt đường trung vị | 2,3 cm | 2,2 cm | 1,8 cm\* | **0,0 cm** | 0,0 cm\* |

\* Đo trong lúc train (log E3), cùng định nghĩa.

**Bảng 3b.** Bề mặt **render** trên frame eval, đường 1–30 m, gộp front/left/right (chi tiết: [flatness.md](../../server_results/paper_084/compare/flatness.md)). Thấp hơn là tốt hơn.

| Chỉ số | Dịch làn | base | e2 | e2nf | e3 | e3_nd |
|---|---|---|---|---|---|---|
| Độ cao lệch mặt đất thật, trung vị (cm) | 0 m | 34,7 | **1,6** | **1,6** | 2,2 | 239,2 |
| | 3 m | 50,9 | 3,8 | **3,4** | 4,0 | 242,6 |
| Độ cao lệch mặt đất thật, p90 (cm) | 0 m | 593,7 | 5,5 | **5,3** | 6,1 | 1178,9 |
| | 3 m | 671,5 | 19,0 | 20,1 | **16,0** | 1211,9 |
| Lồi lõm giữa 2 pixel kề nhau, trung vị (cm) | 0 m | 8,51 | 0,45 | **0,44** | 0,61 | 90,53 |
| | 3 m | 12,38 | 0,73 | **0,58** | 0,81 | 89,80 |
| Lệch pháp tuyến bề mặt render, trung vị (°) | 0 m | 62,2 | 52,9 | **5,4** | 5,9 | 8,0 |
| | 3 m | 64,7 | 51,7 | **5,7** | 6,9 | 7,9 |
| Độ sâu sai >15% (%) | 0 m | 59,0 | 1,3 | **1,0** | 1,2 | 92,6 |
| | 3 m | 65,4 | 6,5 | 7,0 | **4,4** | 91,6 |

Tỉ lệ "thủng" (độ đục < 0,95) gần 0% ở **mọi** model, kể cả e3_nd, nên chỉ số này không phân biệt được gì và không được dùng để kết luận.

![Gaussian mặt đường](../../server_results/paper_084/visuals/04_loss/road_gaussians.png)
*Hình 4. Gaussian mặt đường nhìn từ trên xuống. Cột: độ dày, lệch pháp tuyến, khoảng cách tới mặt đường. Hàng: base, e2, e3, và histogram. Ở base và e2, Gaussian mặt đường **xoay ngẫu nhiên** (lệch pháp tuyến rải từ 0° đến 90°). Ở e3, chúng nằm phẳng đúng trên mặt đường.*

**Nhận xét:**
- Ba thay đổi của E2 làm lớp mặt đường **đục hẳn** (độ đục trung vị từ 0,22 lên 1,00) và giảm Gaussian dưới đất 3,5 lần.
- E2 cho độ cao render đúng, nhưng từng Gaussian vẫn xoay lung tung (63°) và pháp tuyến bề mặt render vẫn sai (53°).
- **Loss pháp tuyến + loss dẹt là đủ** để sửa pháp tuyến: E2nf đạt 5,4° ở bề mặt render, không cần điểm giả hay neo.
- **Cần phân biệt hai con số:** 1,2° của E3 là của *từng Gaussian*; bề mặt render của E3 lệch 5,9°.
- **E3 không phẳng hơn E2 ở góc nhìn gốc.** So cặp theo frame, dịch 0 m, E3 − E2: lồi lõm +0,15 cm (khoảng tin cậy 95%: 0,13 đến 0,17), độ cao +0,45 cm (0,16 đến 0,62), tức E3 kém hơn. Cả hai đều ở mức dưới 1 cm. E3 kém E2nf với mức tương tự.
- **E3 tốt hơn khi dịch làn 3 m:** tỉ lệ sai >15% là 4,4%, so với 6,5% (E2) và 7,0% (E2nf). Lợi thế so với E2nf gần như chỉ ở right_camera (9,2% so với 16,9%); ở front và left hai model bằng nhau.

![Quá trình train E3](../../server_results/paper_084/visuals/04_loss/e3_training.png)
*Hình 5. Trong quá trình train: sai số độ sâu trên ảnh train, độ dày, lệch pháp tuyến, khoảng cách tới mặt đường, số Gaussian mặt đường và các loss E3. Các loss hình học hội tụ trong khoảng 2 000 bước sau khi bật.*

### 5.3 Chất lượng ảnh (tổng hợp góc nhìn mới)

**Bảng 4.** Mọi ảnh eval của 6 camera. ↑: cao hơn là tốt hơn, ↓: thấp hơn là tốt hơn.

| Metric | base | e2 | e2nf | e3 | e3_nd |
|---|---|---|---|---|---|
| PSNR ↑ (dB) | **24,17** ± 2,24 | 23,89 | 23,95 | 23,99 | 24,00 |
| SSIM ↑ | **0,699** ± 0,107 | 0,690 | 0,692 | 0,694 | 0,692 |
| LPIPS ↓ | **0,262** ± 0,057 | 0,281 | 0,287 | 0,287 | 0,282 |
| FID dịch làn 2 m ↓ | 82,8 | 85,0 | 82,9 | **82,5** | 84,1 |
| FID dịch làn 3 m ↓ | 101,9 | 101,0 | 98,8 | **98,6** | 101,6 |
| FID nâng camera 1 m ↓ | 102,2 | 101,5 | 99,0 | 99,5 | **97,4** |
| FID dịch actor ↓ | **68,7** | 70,7 | 70,0 | 72,1 | 69,9 |
| FID xoay actor ↓ | **73,0** | 76,7 | 73,5 | 76,1 | 74,9 |

(± là độ lệch chuẩn giữa các ảnh của base.)

**Bảng 5.** PSNR theo camera (dB), toàn ảnh / vùng đường, trên frame eval.

| Camera | base | e2 | e2nf | e3 | e3_nd |
|---|---|---|---|---|---|
| front | 24,96 / 27,45 | 24,60 / 27,23 | 24,66 / 27,37 | 24,72 / 27,35 | 24,75 / 27,33 |
| left | 22,89 / 25,47 | 22,64 / 25,12 | 22,75 / 25,40 | 22,82 / 25,39 | 22,78 / 25,28 |
| right | 22,90 / 29,28 | 22,76 / 29,05 | 22,89 / 29,46 | 22,90 / 29,40 | 22,93 / 29,38 |

**Bảng 5b.** So cặp PSNR theo ảnh với base (clip, 6 camera, nửa độ phân giải). Trong ngoặc: khoảng tin cậy 95%.

| | Ảnh eval, toàn ảnh | Ảnh eval, vùng đường | Ảnh train, toàn ảnh |
|---|---|---|---|
| E2 − base (dB) | −0,33 (−0,36 đến −0,30) | −0,14 (−0,23 đến −0,06) | −0,95 (−1,03 đến −0,88) |
| E3 − base (dB) | −0,23 (−0,27 đến −0,18) | 0,00 (−0,10 đến 0,11) | −0,95 (−1,03 đến −0,87) |
| E3 − E2 (dB) | +0,10 (0,08 đến 0,12) | +0,14 (0,03 đến 0,25) | −0,01 (−0,04 đến 0,03) |

**Nhận xét:**
- **Mức giảm ảnh là nhất quán trong scene này.** E2 kém base ở 99% ảnh eval, E3 kém ở 86%, và khoảng tin cậy không chứa 0. (Bản trước so chênh lệch PSNR với độ lệch chuẩn giữa các ảnh, 2,2 dB, là không phù hợp: độ lệch đó do ảnh khó dễ khác nhau, đã triệt tiêu khi so cặp.)
- **Ở vùng đường, E3 ngang base** (chênh 0,00 dB), nên phần PSNR mất nằm chủ yếu ngoài mặt đường.
- **Tiêu chí "PSNR front không giảm quá 0,3 dB":** E3 giảm 0,24 dB, **đạt**. E2 giảm 0,36 dB, **trượt**. E2nf giảm 0,30 dB, trượt sát ngưỡng. Chênh lệch E2nf và E3 chỉ 0,06 dB, chưa đủ để nói model nào tốt hơn.
- **Góc nhìn ngoại suy:** E3 và E2nf có FID dịch làn 2–3 m gần như bằng nhau (chênh 0,3–0,4 điểm), và đều thấp hơn base ở 3 m. Vì vậy **không thể quy lợi ích này cho điểm giả hay neo**. Chênh lệch FID 1–3 điểm trên 1 scene có thể nằm trong nhiễu.
- **Điểm trừ:** LPIPS tăng khoảng 0,02 (7–10%). FID khi dịch hoặc xoay actor tăng 0,5–4 điểm ở mọi biến thể.
  - Vòng cuối đã tìm ra nguyên nhân: cả 5 model đều chạm trần 5 triệu Gaussian, mà lớp sát đất của các biến thể chiếm 3,1–3,2 triệu (gốc: 1,75 triệu), do thay đổi 3. Bỏ thay đổi 3 thì PSNR hồi hẳn và LPIPS ngoài đường về mức gốc (mục 5.8).
  - Dấu hiệu đã thấy từ đợt đầu: PSNR mất ngoài mặt đường, và PSNR trên ảnh **train** cũng giảm 0,95 dB, tức model khớp ảnh kém đi chứ không chỉ tổng quát hoá kém.

### 5.4 Ablation: bỏ loss độ sâu thì E3 thất bại

`e3_nd` giữ mọi thành phần của E3 trừ loss độ sâu D\*. Kết quả **tệ hơn cả gốc**: 91–96% pixel đường 0–10 m sai, 86–94% là mảng sáng (Bảng 1). Hình học Gaussian thì vẫn "đẹp": phẳng 1,3 mm, lệch pháp tuyến 1°, độ đục 1,0 (Bảng 3).

![e3_nd](../../server_results/paper_084/diag/e3_nd/front_camera/stills/ground_diag_020.png)
*Hình 6. Chẩn đoán e3_nd, front_camera, frame eval 20. Hàng trên: ảnh thật + mask đường, độ sâu SplatAD, độ sâu khi tắt Gaussian dưới đất. Hàng dưới: độ sâu không lệch (giao tia–mặt phẳng), độ đục tích luỹ, phần độ đục từ Gaussian dưới đất. Mặt đường gần như toàn màu vàng (độ sâu trên 100 m) dù độ đục tích luỹ bằng 1.*

![e3](../../server_results/paper_084/diag/e3/front_camera/stills/ground_diag_020.png)
*Hình 7. Cùng frame với e3 (có loss độ sâu): độ sâu mặt đường tăng đều theo khoảng cách, đúng như D\*.*

**Cách giải thích của chúng tôi** (phù hợp với số liệu, nhưng chưa có thí nghiệm tách riêng):
- Camera nhìn mặt đường ở góc **rất xiên** (camera cao khoảng 2 m, mặt đường ở cách 5–10 m).
- Gaussian mặt đường của E3 là những "tấm" dày khoảng 1 mm, cạnh khoảng 2 cm, nằm ngang. Nhìn xiên, mỗi tấm chỉ chiếm một dải rất mảnh trên ảnh, nên tia camera dễ lọt qua khe giữa chúng.
- Không có loss độ sâu, loss ảnh vẫn được thoả mãn bằng cách lấy màu từ Gaussian ở rất xa phía sau. Đây là "con đường rẻ nhất".
- Ở base, Gaussian mặt đường xoay ngẫu nhiên (lệch pháp tuyến 61°), nên nhìn xiên vẫn che được nhiều hơn. Vì vậy base đỡ tệ hơn e3_nd.
- Loss độ sâu chặn đúng con đường rẻ nhất đó, vì nó phạt trọng số nằm sau mặt đường.

**Hệ quả cho thiết kế:** prior hình học (theo kiểu AutoSplat, RoGS) **không thay được** giám sát độ sâu trên tia camera, ít nhất với góc nhìn xiên của camera xe. Hai thứ phải đi cùng nhau.

### 5.5 Ablation: thành phần nào của E3 thật sự cần?

E2nf = E2 + loss pháp tuyến + loss dẹt. Điểm giả và neo tắt, mọi thứ khác giữ nguyên.

| Câu hỏi | Bằng chứng | Kết luận |
|---|---|---|
| Pháp tuyến + dẹt có tác dụng? | Lệch pháp tuyến bề mặt render 52,9° (E2) → 5,4° (E2nf) | **Có**, và tạo gần hết phần cải thiện pháp tuyến của E3 |
| Điểm giả + neo giúp độ sâu gần xe? | 0–10 m: E2nf 0,1 / 0,1 / 0,3%, E3 0,3 / 0,1 / 0,3% (front / left / right) | Không thấy |
| Điểm giả + neo giúp phẳng hơn? | Lồi lõm 0,44 cm (E2nf), 0,61 cm (E3) ở góc gốc | Không, hơi kém hơn |
| Điểm giả + neo giúp khi dịch làn xa? | Dịch 3 m, sai >15%: right 16,9% (E2nf), 9,2% (E3); front, left bằng nhau | **Có, ở right_camera**, rõ nhất ở 4 frame đầu (mục 5.10); 1 scene nên chưa chắc tổng quát |
| Điểm giả + neo giúp ảnh? | PSNR 23,95 và 23,99; LPIPS bằng nhau | Không rõ |

Điểm giả và neo luôn bật cùng nhau, nên chưa tách được phần nào có lợi ở right_camera. Điểm giả chỉ có 2 694 điểm (97,1% ô đường đã có lidar), nên tác dụng của nó trong scene này vốn bị giới hạn. Mục 5.10 có thêm cặp so sánh `r1`–`r5`, cũng bật cả hai.

### 5.6 Mặt đường còn rò bao nhiêu?

Loss D\* ràng buộc độ sâu **kỳ vọng** (trung bình có trọng số), không ràng buộc từng tia phải dừng ở mặt đường. Để kiểm tra, ta tắt các Gaussian nằm dưới đất hơn 0,5 m rồi đo lại.

**Bảng 6.** Mặt đường 0–10 m, frame eval. "Độ đục dưới đất" là phần độ đục trung bình của tia do Gaussian dưới đất đóng góp.

| Camera | Chỉ số | base | e2 | e2nf | e3 | e3_nd |
|---|---|---|---|---|---|---|
| front | Pixel sai, bình thường | 45,0% | 0,2% | 0,1% | 0,3% | 95,6% |
| | Pixel sai, tắt Gaussian dưới đất | 82,7% | **21,2%** | 38,2% | 56,6% | 96,1% |
| | Độ đục dưới đất | 12,4% | **5,2%** | 6,1% | 8,8% | 9,2% |
| left | Pixel sai, tắt Gaussian dưới đất | 92,0% | **12,9%** | 24,6% | 44,1% | 92,9% |
| | Độ đục dưới đất | 13,7% | **1,2%** | 1,5% | 2,7% | 5,5% |
| right | Pixel sai, tắt Gaussian dưới đất | 89,8% | **26,0%** | 43,0% | 73,2% | 96,8% |
| | Độ đục dưới đất | 17,1% | 3,0% | **2,6%** | 5,2% | 7,5% |

- So với base, cả E2, E2nf và E3 đều rò **ít hơn**: 1–9% độ đục nằm dưới đất, base là 12–17%.
- Tắt Gaussian dưới đất thì 13–73% pixel sai trở lại. **Con số này phóng đại độ rò**: gsplat xếp Gaussian theo độ sâu của *tâm*, nên một phần "Gaussian dưới đất" thực ra được trộn **trước** mặt đường; tắt chúng đi là phá chính lớp mặt đường, và một ít trọng số ở rất xa cũng kéo độ sâu trung bình lệch nhiều.
- Đo đúng hơn là **phần trọng số của tia có tâm Gaussian xa hơn 1,15 D\***. Bảng 6b là số đo trên server, 6 camera (thay cho ước lượng trên CPU ở bản trước, vốn thấp hơn thật ở base).

**Bảng 6b.** Trọng số của tia đường nằm **sau** mặt đường (%, frame eval, 6 camera).

| Khoảng cách | base | e2 | e2nf | e3 | e3_nd | r1 | r2 | r2b | r3 | r4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1–10 m | 18,7 | 1,6 | 1,5 | 2,9 | 30,3 | **1,3** | 1,5 | 1,6 | 1,5 | 18,5 |
| 10–30 m | 6,4 | **0,9** | 1,2 | 2,4 | 15,0 | 1,0 | 1,2 | **0,9** | 1,1 | 6,3 |

- Theo trọng số sau mặt đường, E3 rò gần gấp đôi E2, còn E2nf (pháp tuyến + dẹt, không điểm giả, không neo) kín ngang E2. Theo phép "tắt", E2nf nằm giữa E2 và E3 (Bảng 6). `r1` cũng có pháp tuyến + dẹt mà kín ngang hoặc hơn E2 ở cả hai phép đo, nên hai loss này **một mình không gây rò**; phần rò thêm của E3 đi cùng neo + điểm giả: thêm chúng vào `r1` (thành `r5`) cũng làm trọng số sau mặt đường tăng từ 1,3% lên 3,9% (mục 5.10). Chưa tách được neo với điểm giả. Giải thích "Gaussian càng dẹt càng lọt tia" chỉ còn phù hợp với e3_nd, khi không có loss độ sâu (mục 5.4).
- **`r1` kín nhất ở gần xe dù không miễn phạt độ đục**: 1,3% trọng số sau mặt đường, và tắt Gaussian dưới đất chỉ làm 21 / 12 / 20% pixel sai (front / left / right; ngưỡng 30%).
- Tiêu chí kín (pixel sai khi tắt ≤ 30%, trọng số sau mặt đường ≤ 3%): `r1`, `r2`, `r2b`, `e2` đạt; `e2nf`, `e3`, `r3` và `r5` trượt phép "tắt" (`e2nf` 25–43%, `e3` 44–73%, `r3` 19–38%, `r5` 37–46%), `r5` còn trượt cả trọng số sau mặt đường (3,9%). Loss phạt trọng số sau mặt đường (P4) không cần cho `r1`.

### 5.7 Chi phí

| | base | e2 | e2nf | e3 | e3_nd |
|---|---|---|---|---|---|
| Thời gian/bước cuối (ms) | 118 | 126 | 133 | 132 | 128 |
| Thời gian train (phút) | 103\* | 60 | 64 | 64 | 62\* |
| Tốc độ render eval (FPS) | 34,6 | 33,8 | 35,1 | 35,0 | 35,2 |

\* base và e3_nd chạy trên GPU có tiến trình của người khác dùng chung, nên thời gian không so trực tiếp được. E2, E2nf và E3 chạy trên GPU không dùng chung: E3 và E2nf chậm hơn E2 khoảng 5% mỗi bước. So với base thì khó kết luận chính xác; ước chừng E2/E3 tốn thêm 7–12% thời gian train. Tốc độ render không đổi, vì các thay đổi chỉ tác động lúc train. Các run vòng cuối chạy khi GPU có tiến trình của người khác (train 86–122 phút, render 15–18 FPS), nên **không so được** với bảng này; không có lý do để chúng chậm hơn, vì cùng 5 triệu Gaussian và cùng các thành phần.

### 5.8 Vì sao ảnh kém đi: kết quả vòng cuối

**Bảng 7.** Số Gaussian theo vùng trong checkpoint (triệu; mọi model đều chạm trần 5 triệu).

| Vùng | base | e2 | e2nf | e3 | e3_nd | **r1** | r2 | r2b | r3 | r4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Sát mặt đất (±0,3 m), trên ô đường | 1,05 | 1,66 | 1,77 | 1,75 | 1,67 | **0,90** | 2,71 | 2,61 | 2,91 | 1,16 |
| Sát mặt đất (±0,3 m), ngoài ô đường | 0,80 | 1,75 | 1,67 | 1,68 | 1,72 | **0,89** | 0,56 | 0,57 | 0,52 | 0,81 |
| Cao hơn mặt đất trên 0,3 m | 1,84 | 0,87 | 0,84 | 0,85 | 0,87 | **1,91** | 0,96 | 1,02 | 0,92 | 1,89 |
| Gaussian có độ đục < 0,005 (%) | 23,5 | 4,7 | 4,4 | 4,6 | 4,6 | **27,1** | 6,5 | 7,5 | 0,9 | 7,4 |

(Không liệt kê: Gaussian của actor, dưới đất, và ngoài bản đồ độ cao.)

**Bảng 8.** Kết quả vòng cuối so với tiêu chí dừng đặt trước. **Đậm**: đạt. FID, PSNR, LPIPS: mọi ảnh eval của 6 camera.

| | Ngưỡng | base | e2nf | r1 | r2 | r2b | r3 | r4 |
|---|---|---|---|---|---|---|---|---|
| PSNR (dB) | giảm ≤ 0,3 | 24,17 | **23,95** | **24,19** | **23,94** | **23,93** | **24,03** | **24,20** |
| PSNR front_camera, so với base (dB) | giảm ≤ 0,3 | – | −0,30 ✗ | **+0,02** | −0,41 ✗ | **−0,23** | **−0,22** | **+0,04** |
| LPIPS, so với base | tăng ≤ 0,01 | 0,2617 | +0,0249 ✗ | +0,0110 ✗ | +0,0126 ✗ | **+0,0081** | +0,0124 ✗ | **−0,0046** |
| SSIM | – | 0,699 | 0,692 | 0,704 | 0,692 | 0,690 | 0,693 | 0,702 |
| FID dịch làn 2 m | không tăng | 82,8 | 82,9 ✗ | **79,1** | **80,8** | 83,0 ✗ | **81,5** | **82,2** |
| FID dịch làn 3 m | không tăng | 101,9 | **98,8** | **97,1** | **97,0** | **99,7** | **98,5** | 102,1 ✗ |
| FID nâng camera 1 m | – | 102,2 | 99,0 | 94,6 | 97,7 | 103,4 | 98,8 | 98,2 |
| FID dịch / xoay actor | – | 68,7 / 73,0 | 70,0 / 73,5 | 65,8 / 72,1 | 69,1 / 74,5 | 68,8 / 73,7 | 68,5 / 74,4 | 66,8 / 72,0 |
| Pixel đường sai >15%, 0–10 m, front / left / right (%) | giảm ≥ một nửa | 45 / 77 / 66 | **0,1 / 0,1 / 0,3** | **0,0 / 0,1 / 0,2** | **0,1 / 0,1 / 0,2** | **0,2 / 0,1 / 0,2** | **0,1 / 0,1 / 0,2** | 47 / 79 / 65 ✗ |
| Pixel sai khi tắt Gaussian dưới đất (%) | ≤ 30 | 83 / 92 / 90 | 38 / 25 / 43 ✗ | **21 / 12 / 20** | **26 / 20 / 29** | **22 / 14 / 22** | 38 / 19 / 30 ✗ | 83 / 93 / 89 ✗ |
| Trọng số sau mặt đường, 1–10 m (%) | ≤ 3 | 18,7 | **1,5** | **1,3** | **1,5** | **1,6** | **1,5** | 18,5 ✗ |
| Lệch pháp tuyến bề mặt render, trung vị (°) | – | 62,2 | 5,4 | 4,8 | 5,9 | 55,0 | 6,1 | 62,1 |

**Không run nào đạt đủ.** `r1` trượt LPIPS 0,0010. `r2b` trượt FID dịch 2 m 0,2 điểm (gần như chắc chắn trong nhiễu), nhưng mặt đường của nó không phẳng (pháp tuyến lệch 55°) và PSNR giảm. Theo tiêu chí đặt trước, thí nghiệm **dừng** ở đây. Một biến thể `r1` với λ dẹt/pháp tuyến nhỏ hơn (bản trước gọi là `r5`) không chạy: nó chỉ nhằm qua ngưỡng 0,001 trên chính tập eval đã dùng để so 10 model. Tên `r5` từ nay chỉ run khác, ở mục 5.10.

**Bảng 9.** So cặp PSNR theo ảnh (120 ảnh eval, front / left / right, độ phân giải đầy đủ). Trong ngoặc: khoảng tin cậy 95%, block bootstrap khối 5 frame; chỉ gồm dao động giữa các frame, không gồm seed.

| Hiệu | Toàn ảnh (dB) | Vùng đường (dB) |
|---|---|---|
| e2 − base | −0,25 (−0,28 đến −0,21) | −0,27 (−0,36 đến −0,14) |
| e2nf − base | −0,15 (−0,18 đến −0,11) | +0,01 (−0,05 đến +0,11) |
| e3 − base | −0,10 (−0,14 đến −0,06) | −0,02 (−0,11 đến +0,11) |
| **r1 − base** | **+0,03** (0,00 đến +0,09) | **+0,25** (+0,19 đến +0,34) |
| r2 − base | −0,17 (−0,20 đến −0,14) | −0,25 (−0,31 đến −0,15) |
| r2b − base | −0,15 (−0,17 đến −0,11) | −0,20 (−0,27 đến −0,11) |
| r3 − base | −0,09 (−0,10 đến −0,06) | −0,07 (−0,12 đến +0,01) |
| r4 − base | +0,03 (+0,01 đến +0,05) | 0,00 (−0,04 đến +0,05) |
| r1 − e2nf (chỉ khác thay đổi 3) | +0,18 (+0,14 đến +0,24) | +0,24 (+0,18 đến +0,29) |
| r5 − base (bổ sung, mục 5.10) | +0,08 (+0,05 đến +0,11) | +0,21 (+0,15 đến +0,32) |
| r5 − r1 (thêm điểm giả + neo) | +0,04 (0,00 đến +0,07) | −0,04 (−0,11 đến +0,04) |
| r5 − e3 (chỉ khác thay đổi 3) | +0,18 (+0,14 đến +0,22) | +0,23 (+0,17 đến +0,31) |

**Bảng 10.** Chất lượng ảnh tách vùng (6 camera).

| | base | e2 | e2nf | e3 | **r1** | r2 | r2b | r3 | r4 |
|---|---|---|---|---|---|---|---|---|---|
| PSNR vùng đường | 28,18 | 28,05 | 28,25 | 28,19 | **28,52** | 27,99 | 28,00 | 28,18 | 28,22 |
| PSNR ngoài đường | 23,22 | 22,90 | 22,94 | 22,99 | 23,18 | 22,98 | 22,96 | 23,05 | **23,26** |
| dLPIPS vùng đường | 0,1054 | 0,1035 | 0,1105 | 0,1111 | 0,1179 | 0,1025 | **0,0974** | 0,1025 | 0,1036 |
| dLPIPS ngoài đường | 0,1585 | 0,1795 | 0,1783 | 0,1778 | 0,1571 | 0,1740 | 0,1745 | 0,1739 | **0,1557** |

**Nhận xét:**
- **Thay đổi 3 (không phạt độ đục) là nguyên nhân chính làm ảnh kém đi.** `r1` khác `e2nf` đúng một điểm này và lấy lại 0,24 dB PSNR (mọi ảnh), LPIPS giảm 0,014, dLPIPS ngoài đường 0,1783 → 0,1571 (base 0,1585). Số Gaussian cao hơn mặt đất hồi từ 0,84 lên 1,91 triệu.
- **Thay đổi 3 cũng không cần cho độ kín.** Bỏ nó đi, mặt đường còn kín hơn (Bảng 6b) dù độ đục trung vị của lớp sát đất chỉ 0,21 (`e2nf`: 1,00). Loss độ sâu D\* đã đủ giữ trọng số ở mặt đường.
- **Giả thuyết ở bản trước ("ngân sách dồn ra mặt đất ngoài đường") chỉ đúng một nửa.** `r2` chỉ miễn phạt trên ô đường, và Gaussian ngoài đường giảm thật (1,67 → 0,56 triệu). Nhưng chúng dồn vào chính mặt đường (2,71 triệu), phần cao hơn mặt đất chỉ hồi lên 0,96 triệu, và ảnh không khá hơn. Cơ chế phù hợp: MCMC thêm Gaussian theo độ đục, nên **vùng nào được miễn phạt thì vùng đó hút ngân sách**, bất kể ở đâu.
- **MCMC tới bước 25000** giúp base một ít (LPIPS −0,005, Gaussian chết 23,5% → 7,4%), nhưng hầu như không giúp `r3` so với `r2` ở LPIPS, và làm mặt đường rò hơn ở phép "tắt".
- **`r1` hơn base ở PSNR vùng đường** (+0,25 dB, 85% số ảnh). Toàn ảnh coi như ngang.

**Vì sao LPIPS của `r1` vẫn tăng:** toàn bộ phần tăng nằm ở mặt đường (dLPIPS đường +0,0125, ngoài đường −0,0014), lớn nhất ở camera trước (+0,033 trên đường). Nhựa đường của `r1` mịn hơn base (Hình 8), khớp với hai số liệu:
- Trên ô đường, `r1` còn 0,67 triệu Gaussian có độ đục > 0,02 (base 0,92), và chúng to hơn (hai cạnh trung vị 15,5 × 55,6 mm so với 12,3 × 41,3 mm).
- Loss dẹt/pháp tuyến làm mịn mặt đường trong cả hai cặp so sánh: `e2` → `e2nf` dLPIPS đường +0,0070, `r2b` → `r2` +0,0051.

Vân "thật" của base cũng không hẳn đúng: nó gồm các Gaussian hình kim (Hình 8), nhưng LPIPS thích vân nhiễu hơn vân mịn. Chưa có phép đo nào tách hai thứ này.

![Vân mặt đường](hinh_03/hinh8_van_mat_duong.jpg)
*Hình 8. front_camera, frame eval giữa, góc nhìn gốc, chỉ Gaussian tĩnh. `base` có nhiều vệt kim, `r1` mịn nhất, `r2b` nhiều vân nhất.*

**Điểm yếu khi dịch làn xa:** ở right_camera dịch 3 m, `r1` có 20,0% pixel đường sai độ sâu >15%, kém nhất trong các biến thể có loss độ sâu (e2nf 16,9; r2 9,4; e3 9,2; e2 8,5; r3 8,0; r2b 4,9). Bề mặt nhô cao hơn 20 cm ở vùng sát xe (Hình 9). Ở front và left, `r1` tốt nhất hoặc gần tốt nhất (0,2% và 2,4%). Nguyên nhân nằm ở **hướng dịch**, không phải ở bản thân right_camera: xem mục 5.10. FID dịch làn 3 m của `r1` vẫn tốt hơn base, vì FID nhìn cả ảnh.

![Dịch 3 m, right_camera](hinh_03/hinh9_dich_3m_right.jpg)
*Hình 9. right_camera dịch 3 m, frame eval giữa: độ cao bề mặt render trừ mặt đất thật (đỏ: cao hơn, xanh dương: thấp hơn, thang ±20 cm). Đây là một frame; số trung bình ở đoạn trên.*

### 5.9 Phép đo độc lập: điểm lidar thật và lidar do model render

Bảng 1–3 dùng D\* dựng từ bản đồ độ cao, cùng kiểu với tín hiệu giám sát. Để loại trừ thiên vị đó, ta so độ sâu render trực tiếp với **từng điểm lidar**, không qua bản đồ: Pandar64 (lần quét eval, 6 camera) và **PandarGT** (lidar hướng trước, **không dùng khi train ở bất kỳ model nào**, 3 camera trước).

**Bảng 11.** Độ sâu render so với điểm lidar thật: tỉ lệ sai >15% (%).

| Lidar, vùng | Khoảng cách | Số điểm (nghìn) | base | e2 | e2nf | e3 | **r1** | r2 | r2b |
|---|---|---|---|---|---|---|---|---|---|
| Pandar64, đường | 1–10 m | 297 | 65,3 | 0,3 | 0,1 | 0,1 | **0,1** | 0,1 | 0,2 |
| | 10–30 m | 475 | 44,2 | **0,3** | **0,3** | 0,4 | 0,4 | **0,3** | **0,3** |
| | 30–60 m | 44 | 16,7 | 0,6 | 0,6 | **0,6** | 0,9 | 0,6 | 0,6 |
| PandarGT, đường | 1–10 m | 572 | 34,8 | 0,0 | 0,0 | 0,1 | **0,0** | 0,0 | 0,1 |
| | 10–30 m | 915 | 30,0 | 0,0 | 0,0 | 0,0 | **0,0** | 0,0 | 0,0 |
| | 30–60 m | 64 | 16,1 | 0,2 | 0,3 | **0,2** | 0,4 | 0,2 | 0,2 |
| Pandar64, mặt đất ngoài đường | 1–10 m | 122 | 84,8 | 13,2 | 13,0 | 10,3 | 14,1 | **9,1** | 12,3 |
| Pandar64, vật trên mặt đất | 1–10 m | 396 | 26,0 | 24,9 | 25,0 | 25,0 | **24,5** | 24,7 | 24,6 |

- Kết luận về độ sâu **không phải do phép đo**: với điểm lidar thật, pixel đường 1–10 m sai từ 35–65% xuống tối đa 0,3%. Sai số tương đối trung vị của `r1` ở 1–10 m là 0,8–0,9% (base 7–70%), lệch dương 0,3–0,4% (bề mặt hơi xa).
- **Mặt đất ngoài đường (vỉa hè, cỏ) cũng được sửa** (85% xuống 9–14%) dù loss độ sâu chỉ áp cho pixel đường.
- **Vật trên mặt đất gần như không đổi** (26% và 24–25%): đúng như thiết kế, vì các cải tiến chỉ nhắm vào mặt đất. Phần lớn lỗi ở đây có thể do vật chuyển động (điểm lidar trên chúng không bị loại) và độ sâu lẫn biên vật.

**Bảng 12.** Lidar do model render (frame eval).

| | base | e2 | e2nf | e3 | **r1** | r2 | r2b | r3 | r4 |
|---|---|---|---|---|---|---|---|---|---|
| Sai số độ sâu kỳ vọng, trung vị (L2) ↓ | 0,0241 | 0,0215 | 0,0203 | 0,0217 | **0,0191** | 0,0200 | 0,0208 | 0,0200 | 0,0236 |
| Sai số độ sâu trung vị, trung vị (L2) ↓ | 0,0187 | 0,0163 | **0,0156** | 0,0174 | 0,0159 | 0,0158 | 0,0164 | 0,0158 | 0,0186 |
| Chamfer, độ sâu trung vị ↓ | 2,53 | 2,73 | 2,58 | 2,55 | 2,39 | 2,41 | 2,93 | 2,71 | **2,26** |
| RMSE cường độ ↓ | 0,0608 | 0,0617 | 0,0614 | 0,0617 | 0,0611 | 0,0615 | 0,0618 | 0,0615 | **0,0606** |
| Độ chính xác ray drop ↑ | 0,948 | 0,946 | 0,947 | 0,948 | **0,948** | 0,947 | 0,946 | 0,947 | 0,947 |

- **Lidar không kém đi**: `r1` giảm sai số độ sâu kỳ vọng 21%, cường độ và ray drop gần như không đổi (chênh dưới 1%). Chamfer dao động giữa các model hơn 10% nên không dùng để kết luận.

**Phép đo không dùng được:** PSNR mặt đường khi dịch làn so với ảnh thật warp. Mức trần (warp ảnh thật sang frame kề) là 25,4 dB, mà **mọi** model đều đạt 26–27 dB ở mọi khoảng dịch, tức phép đo đã bão hoà; hơn nữa bản đo này chưa xử lý rolling shutter. Vì vậy **không** dùng nó để xếp hạng.

### 5.10 Dịch làn theo camera và run bổ sung `r5`

Hai câu hỏi còn lại sau vòng cuối: vì sao `r1` yếu ở right_camera khi dịch xa trong khi front và left lại tốt, và neo + điểm giả của E3 có giữ được hình học dịch làn mà không hại ảnh không. Câu thứ hai được trả lời bằng run `r5` = `r1` + điểm giả + neo (tức `e3` nhưng vẫn phạt độ đục). `r5` chạy **sau khi đã có kết quả vòng cuối** nên chỉ là thăm dò, không phải run đặt trước; tiêu chí đánh giá giữ nguyên. Mã train, mask và ô đường trùng các run cũ (mask và `road_prior.npz` giống từng byte, cùng commit). Checkpoint của `r5` **không kéo về được** (server đóng giữa chừng), nên không có Gaussian theo vùng, hình mới hay clip của `r5`; mọi số dưới đây đã đo xong trên server.

**Bảng 13.** `r5` so với tiêu chí dừng ở Bảng 8. **Đậm**: tốt nhất trong bốn model.

| | Ngưỡng | base | e3 | r1 | r5 |
|---|---|---|---|---|---|
| PSNR / PSNR vùng đường (dB) | giảm ≤ 0,3 | 24,17 / 28,18 | 23,99 / 28,19 | 24,19 / **28,52** | **24,22** / 28,50 |
| LPIPS, so với base | tăng ≤ 0,01 | **0,2617** | +0,0249 ✗ | +0,0110 ✗ | +0,0171 ✗ |
| dLPIPS vùng đường / ngoài đường | – | **0,1054** / 0,1585 | 0,1111 / 0,1778 | 0,1179 / **0,1571** | 0,1229 / 0,1584 |
| FID dịch làn 2 m / 3 m | không tăng | 82,8 / 101,9 | 82,5 / 98,6 | 79,1 / 97,1 | **78,9 / 95,2** |
| FID nâng camera 1 m | – | 102,2 | 99,5 | 94,6 | **93,8** |
| Pixel đường sai >15%, 0–10 m, front / left / right (%) | giảm ≥ một nửa | 45 / 77 / 66 | 0,3 / 0,1 / 0,3 | **0,0 / 0,1 / 0,2** | **0,0 / 0,1 / 0,2** |
| Pixel sai khi tắt Gaussian dưới đất (%) | ≤ 30 | 83 / 92 / 90 | 57 / 44 / 73 ✗ | **21 / 12 / 20** | 42 / 37 / 46 ✗ |
| Trọng số sau mặt đường, 1–10 m (%) | ≤ 3 | 18,7 ✗ | 2,9 | **1,3** | 3,9 ✗ |
| Độ cao lệch / lệch pháp tuyến bề mặt render, trung vị, góc gốc | – | 34,7 cm / 62,2° | 2,2 cm / 5,9° | **1,2 cm / 4,8°** | 1,7 cm / 7,3° |
| Lidar render, sai số độ sâu kỳ vọng (L2) | – | 0,0241 | 0,0217 | **0,0191** | 0,0193 |

**Bảng 14.** Pixel đường sai độ sâu >15% khi dịch làn (%). Gộp front, left, right: tính theo pixel; right_camera: trung bình theo frame.

| | Dịch (m) | e3 | r1 | r5 | r13 (thêm 06/12) |
|---|---|---|---|---|---|
| Gộp 3 camera | 1 | 2,0 | 1,8 | 2,5 | **0,5** |
| | 2 | 2,8 | 4,0 | 3,7 | **1,3** |
| | 3 | 4,4 | 7,6 | 6,9 | **2,2** |
| front_camera | 3 | 0,5 | 0,2 | **0,1** | 0,4 |
| left_camera | 3 | 3,4 | **2,4** | 2,8 | 2,8 |
| right_camera | 0 | 2,8 | 2,3 | 2,5 | **1,9** |
| | 1 | 4,5 | 4,4 | 6,6 | **0,8** |
| | 2 | 6,4 | 10,6 | 9,5 | **2,7** |
| | 3 | 9,1 | 19,9 | 17,6 | **3,3** |

**Nhận xét về `r5`:**
- **So với `e3`:** ảnh tốt hơn rõ (PSNR +0,18 dB, hơn ở 85% số ảnh). Trọng số sau mặt đường (3,9 so với 2,9%) và pháp tuyến (7,3° so với 5,9°) thì kém hơn.
- **So với `r1`:** ngang về PSNR (khoảng tin cậy chứa 0) và FID dịch 3 m thấp hơn 1,9 (chưa biết có ngoài nhiễu không). Độ kín, pháp tuyến, LPIPS đều kém hơn. Phần LPIPS tăng thêm nằm ở vùng đường (dLPIPS 0,1229 so với 0,1179).
- **Không sửa được right_camera:** `r5` − `r1` ở 3 m là −2,4 điểm, khoảng tin cậy 95% (bootstrap khối 5 frame) −13,9 đến +5,7. `r5` kém `e3` 8,4 điểm (4,7 đến 12,1).
- Vì vậy `r5` **không thay** `r1`.

**Vì sao right_camera: hướng dịch, không phải camera.** Scene 084 chỉ đo dịch sang **trái** (`lane_shift_sign = −1`). Ở góc gốc `r1` còn tốt hơn `e3` ở right_camera (2,3 so với 2,8%); nó chỉ kém dần khi dịch xa. Lúc dịch trái 3 m, right_camera là camera duy nhất phải nhìn đường nó chưa từng thấy:

**Bảng 15.** Dịch trái 3 m: điểm đường (1–30 m) trong ảnh so với ảnh train. Tính xấp xỉ: góc camera cố định, bỏ qua vật che.

| | front | left | right |
|---|---|---|---|
| Chính camera đó từng thấy điểm này khi train | 99% | 100% | **25%** |
| Hướng nhìn lệch so với ảnh train gần nhất, trung vị | 8° | 7° | **35°** |

Ở vị trí gốc, phần đường trong 0–3,4 m bên phải xe nằm dưới mép ảnh right_camera. Sau khi dịch, dải này chiếm **75%** số pixel đường của right_camera, mà chính nó mới thấy 1%. Dải đó chỉ được các camera trước, sau và chéo thấy, chủ yếu theo hướng dọc đường, còn lúc dịch right_camera nhìn ngang đường (lệch khoảng 44°).

**Bảng 16.** Gaussian mặt đường (độ đục > 0,02, cách mặt đất ≤ 0,3 m), đoạn giữa cảnh, từ checkpoint.

| Dải (so với quỹ đạo) | Model | Mật độ (/m²) | Cạnh dài trung vị (mm) | Diện tích do Gaussian dài > 20 cm | Độ cao so với mặt đất, p5 đến p95 (cm) |
|---|---|---|---|---|---|
| Phải 0–3,4 m | r1 | 249 | 63 | 57% | −9,2 đến +4,3 |
| | e3 | 439 | 30 | 16% | −0,6 đến +0,6 |
| | e2nf | 461 | 28 | 37% | −5,7 đến +3,6 |
| | r2b | 699 | 21 | 36% | −7,7 đến +3,4 |
| | r13 (thêm 06/12) | 303 | 78 | 0,2% | −8,7 đến +4,0 |
| Trái 3,4–7 m | r1 | 513 | 48 | 33% | −6,4 đến +8,5 |
| | e3 | 591 | 31 | 6% | −1,9 đến +6,3 |
| | r13 (thêm 06/12) | 539 | 53 | 2,2% | −6,0 đến +8,3 |

*Ghi chú 06/12:* hàng `r13` đo bằng `lanecheck/gauss_strips.py` (tái tạo đúng số `r1` ở trên). Loss độ rộng giữ gần như mọi Gaussian mặt đường dưới 10 cm (p90 cạnh dài 98 mm), nên diện tích do Gaussian dài > 20 cm gần như bằng 0. Cạnh dài *trung vị* lại lớn hơn `r1` (78 so với 63 mm), mật độ cũng cao hơn (303 so với 249/m²); chưa kiểm tra lý do. Ở đầu cảnh (y < −64 m), dải phải 0–3,4 m: `r13` có 116 Gaussian/m² (`r1` 74, `e3` 254).

Ở dải chưa thấy, `r1` thưa hơn `e3` gần hai lần; ở dải left nhìn rõ, hai model gần bằng nhau. Điều này phù hợp với việc `r1` vẫn phạt độ đục nên ít Gaussian ở nơi ít quan sát.

**Hai yếu tố tách được ở right_camera, dịch 3 m** (pixel sai >15%, trung bình theo frame):

| 4 frame đầu / 36 frame còn lại (%) | Không neo, không điểm giả | Có neo + điểm giả |
|---|---|---|
| Miễn phạt độ đục | `e2nf`: 88,4 / 8,9 | `e3`: 38,6 / 5,9 |
| Phạt như gốc | `r1`: 85,7 / 12,6 | `r5`: 33,4 / 15,8 |

- **4 frame đầu:** neo + điểm giả giúp nhiều, dù có miễn phạt hay không. Đây là đầu cảnh, điểm đường chỉ có khoảng 11 ảnh train thấy (cả tuyến: 19), và `r1` còn 74 Gaussian/m² (`e3` 254).
- **36 frame còn lại:** lợi thế của `e3` đi cùng **miễn phạt độ đục**, không phải neo: `r5` có neo mà vẫn sai 15,8%. Chênh lệch `r1` − `e2nf` là +3,8 điểm nhưng khoảng tin cậy chứa 0 (−3,1 đến +9,4); `r5` − `e3` là +9,9 (7,2 đến 13,0).
- **Neo + điểm giả đi kèm rò nhiều hơn và pháp tuyến xấu hơn** ở cả hai cặp: trọng số sau mặt đường 1,5 → 2,9% (`e2nf` → `e3`) và 1,3 → 3,9% (`r1` → `r5`); pháp tuyến 5,4 → 5,9° và 4,8 → 7,3°.

**Mức chắc chắn.**
- Đo được: kết quả theo mức dịch, thống kê Gaussian. Tương đối chắc: vùng nhìn ở Bảng 15 (xấp xỉ, nhưng chênh 25% so với 99–100% lớn hơn nhiều sai số của xấp xỉ).
- **Suy luận, chưa chứng minh:** Gaussian thưa và to làm bề mặt nhô lên. Mật độ khớp thứ hạng lỗi tốt (36 frame sau: `r2b` 4,4%, `e3` 5,9%, `e2nf` 8,9%, `r1` 12,6%), trừ `e3` và `e2nf` gần bằng nhau về mật độ. Tỉ lệ Gaussian dài không giải thích hết: `r2b` 36% mà lỗi thấp nhất.
- Chỉ 1 scene, và 4 frame đầu là các frame liền nhau nên không độc lập.
- **Dự đoán chưa kiểm tra:** nếu dịch sang phải thì left_camera sẽ là camera yếu. Trên nhiều scene có hướng dịch khác nhau thì kiểm tra được điều này.

Script: [docs/phan_tich_03](phan_tich_03/) (vùng nhìn, Gaussian theo dải, so cặp).

### 5.11 Vòng bổ sung: sửa lỗi độ sâu khi dịch làn (`r6`–`r14`), model chốt `r13`

Vòng này chạy **sau khi đã chốt `r1`**, với mục tiêu mới là độ sâu mặt đường khi dịch làn. Vì vậy đây là kết quả thăm dò, không phải kế hoạch đặt trước (xem Hạn chế 2). Điều kiện train như mục 4.2; mã là bản sao `road_geometry/` của `r1` cộng các cờ mới, mặc định tắt.

**Cách đo** ([`lanecheck/`](../lanecheck/)). Dùng right_camera và left_camera, 40 frame eval mỗi camera, dịch ngang −3, −2, 0, +2, +3 m. Scene 084 có `lane_shift_sign = −1`, nên **+3 m là dịch trái** (như mục 5.10), −3 m là dịch phải. D\* là tia cắt bản đồ độ cao dựng từ lidar eval, như mục 4.1. Một pixel tính là sai khi độ sâu ED lệch D\* hơn 15%, hoặc tia không gặp bề mặt (độ đục tích luỹ < 0,5). "4 frame đầu" là frame eval 0–3, đoạn đầu cảnh có ít ảnh train nhất. Ảnh so sánh ở [`server_results/lanecheck/figs`](../../server_results/lanecheck/figs/).

**Chẩn đoán (đo được, không suy đoán).**
1. **Lỗi của `r1` là báo gần, và toàn bộ nằm ở phương ngang.** Ở right_camera dịch trái 3 m, 4 frame đầu, 85% pixel sai. Tâm trung bình (theo trọng số render) của Gaussian trên tia lệch về phía camera khoảng 0,6 m so với điểm tia chạm đất; phần do độ cao gần bằng 0. Gaussian mặt đường ở các pixel sai có trục lớn khoảng 42 cm, ở đầu cảnh khoảng 2 m. ED lấy độ sâu theo tâm Gaussian, nên Gaussian càng rộng, nhìn càng xiên thì càng báo gần. Đây là lý do của thành phần (1).
2. **Sửa (1) làm lộ lỗi bên dưới** (`r6`). Trong dải ±0,3 m, trục lớn p99 chỉ còn 10 cm, nhưng lỗi còn lại đổi dấu thành báo xa. Ở `r6`, khoảng 11,5 nghìn Gaussian rộng nằm sâu khoảng 1 m dưới mặt đường (độ đục 0,84) nhận 17–49% trọng số của tia đường. Chúng là một **"lớp đỡ"** che lỗ của lớp mặt đường. Đây là lý do của (2) và (3).
3. **Xoá lớp đỡ thì tia lọt xa hơn** (`r8` = (1)+(2)+(3)). Lớp mặt đường nhận khoảng 90% trọng số. Khoảng 10% còn lại xuyên tới Gaussian rộng ở ô không phải đường hoặc ngoài lưới ô đường, rất xa. Chúng chỉ nhận khoảng 1% trọng số, nhưng góp +35 đến +63 điểm phần trăm sai số. Kết quả là front_camera ở đúng tư thế thật cũng sai 9,6% (`r6`: 0,1%). `r11` (phạt cả Gaussian sâu ở ô không phải đường) tệ hơn hẳn: right_camera dịch trái 3 m sai 52%, front 16,6%. Mặt đường chưa kín thì xoá thêm "đỡ" chỉ làm tia lọt xa hơn. Đây là lý do của (4): giám sát độ sâu trực tiếp ở góc dịch.

Hai run khác: `r7` (= `r6` + neo) kém `r6` (right_camera dịch trái 3 m: 63,6 / 13,1% ở 4 frame đầu / các frame sau); `r10` (= `r8`, miễn phạt độ đục trên ô đường) chỉ tốt hơn `r8` vừa phải.

**Bảng 17.** Ablation 4 thành phần. Pixel đường sai >15% (%). "Front" là front_camera ở đúng tư thế thật, frame eval. "Lidar ngoài đường" là điểm Pandar64 thật trên mặt đất ngoài đường, 1–10 m.

| Model | Thành phần | Right dịch trái 3 m, 4 frame đầu | Right dịch trái 3 m, frame 4+ | Left dịch phải 3 m, 4 frame đầu | Right dịch phải 3 m, frame 4+ | Front | Lidar ngoài đường | LPIPS |
|---|---|---|---|---|---|---|---|---|
| `r1` | – | 84,7 | 12,9 | 78,7 | 3,2 | 0,1 | 14,1 | **0,2727** |
| `r14` | (4) | 89,2 | 19,1 | 90,8 | **2,9** | 0,0 | 7,4 | 0,2742 |
| `r6` | (1) | 38,0 | 7,5 | 32,0 | 3,1 | 0,1 | 10,1 | 0,2738 |
| `r12` | (1)(4) | 50,3 | 4,0 | 48,7 | 3,0 | 0,0 | 11,6 | 0,2741 |
| **`r13`** | (1)(2)(4) | 15,4 | 1,9 | 8,6 | 3,1 | 0,1 | 4,7 | 0,2765 |
| `r8` | (1)(2)(3) | 30,5 | 13,8 | 17,8 | 3,8 | 9,6 | 5,5 | 0,2751 |
| `r9` | (1)(2)(3)(4) | **4,1** | **1,5** | **2,0** | 8,6 | 0,0 | **3,3** | 0,2770 |

- **Mỗi thành phần đều có tác dụng, và chúng tác động lẫn nhau.** (4) đứng một mình vô dụng (`r14` ≈ `r1`): camera ảo chỉ phạt báo xa, còn lỗi của `r1` là báo gần. (4) chỉ có ích khi đã có (1) và (2) (`r13` so với `r6`). `r12` kém `r6` ở 4 frame đầu; điều này chưa giải thích được.
- **(3) có lợi lớn ở đầu cảnh nhưng gây một lỗi mới.** Ở right_camera dịch phải 3 m, frame 10–13, một dải đường xa (2–4 nghìn pixel) bị báo gần, bề mặt mịn chứ không phải Gaussian lơ lửng. Ở frame 10: `r8` sai 94,6%, `r9` 99,9%; `r12`, `r13`, `r14` khoảng 4,8%. Cơ chế phù hợp với điểm 3 ở trên: (3) xoá lớp đỡ, trọng số rò sang Gaussian rộng dưới ô bên cạnh nằm gần camera hơn theo tia, và camera ảo không phạt báo gần. Riêng frame 13, mọi model đều sai khoảng 57%, nhiều khả năng do vật che thật.
- Ảnh gần như không đổi: PSNR các run trong khoảng 24,13–24,21 dB. LPIPS tăng dần theo số thành phần.

**Bảng 18.** Base, `r1`, `r13`, `r9` theo camera và hướng dịch. Pixel đường sai >15% (%), 4 frame đầu / frame 4 trở đi.

| Camera, dịch | base | r1 | **r13** | r9 |
|---|---|---|---|---|
| right, không dịch | 71,2 / 65,5 | 0,4 / 1,3 | 0,3 / 1,1 | 0,3 / 1,1 |
| right, dịch trái 3 m | 69,8 / 56,6 | 84,7 / 12,9 | 15,4 / 1,9 | **4,1 / 1,5** |
| right, dịch phải 3 m | 90,6 / 91,8 | 1,8 / 3,2 | **1,7 / 3,1** | 1,9 / 8,6 |
| left, không dịch | 76,5 / 75,1 | 4,1 / 0,3 | 0,5 / 0,3 | 0,4 / 0,3 |
| left, dịch trái 3 m | 88,0 / 93,3 | 4,1 / **1,9** | 1,9 / 2,6 | 1,9 / 2,5 |
| left, dịch phải 3 m | 85,1 / 60,3 | 78,7 / 3,7 | 8,6 / 2,1 | **2,0 / 1,0** |

- **Base sai ở mọi góc, kể cả tư thế thật, và luôn báo xa** (trung vị +18% đến hơn +1000%). Ở các pixel sai, trọng số rơi vào Gaussian nằm sau điểm chạm đất hàng mét, sâu dưới mặt đất 1–25 m, trục lớn 1–15 m. Đây là lỗi rò ở mục 2, không phải lỗi của dịch làn.
- **Dự đoán ở mục 5.10 đúng:** khi dịch phải, left_camera thành camera yếu của `r1` (78,7% ở 4 frame đầu), đối xứng với right_camera khi dịch trái.

**Bảng 19.** 54 góc nhìn trong bộ ảnh báo cáo (right: frame 0, 1, 10, 13, 17, 34; left: frame 0, 5, 20; dịch −3, −2, 0, +2, +3 m; front: frame 0, 10, 20; dịch −3, 0, +3 m). Pixel đường sai >15% theo từng góc (%).

| | base | r1 | **r13** | r9 |
|---|---|---|---|---|
| Trung bình | 67,9 | 16,6 | **7,8** | 8,3 |
| Trung vị | 74,8 | 2,3 | **0,8** | 0,9 |
| Góc tệ nhất | 95,2 | 100,0 | **79,8** | 99,9 |
| Số góc sai >15% | 54 | 11 | 9 | **5** |
| Số góc sai >50% | 43 | 8 | **3** | **3** |

Hai góc nặng nhất của `r13` đều ở đầu cảnh, right_camera frame 1: dịch trái 2 m sai 79,8%, dịch trái 3 m sai 40,8% (`r9`: 0,3 và 2,7%). Như vậy camera ảo tập trong khoảng 0,5–2 m vẫn chưa đủ ở đoạn ít ảnh train này. Hai góc nặng nhất của `r9` là right_camera dịch phải 3 m, frame 10 và 13 (99,9 và 99,2%; `r13`: 4,8 và 58,6%).

**Bảng 20.** Các phép đo còn lại (frame eval). Từ hàng "Pixel đường sai >15%, 0–10 m" đến hàng Chamfer, số của `r13` đo bằng `lanecheck/diag.sh` (cùng script với base, `r1`); `r9` chưa đo các hàng này.

| | base | r1 | **r13** | r9 |
|---|---|---|---|---|
| PSNR / PSNR vùng đường (dB) | 24,17 / 28,18 | 24,19 / **28,52** | **24,20** / 28,51 | 24,18 / 28,39 |
| LPIPS (so với base) | **0,2617** | +0,0110 | +0,0148 | +0,0153 |
| dLPIPS vùng đường / ngoài đường | **0,1054** / 0,1585 | 0,1179 / 0,1571 | 0,1209 / 0,1580 | 0,1235 / **0,1559** |
| FID dịch làn 2 m / 3 m | 82,8 / 101,9 | **79,1 / 97,1** | 82,4 / 98,9 | 79,6 / 98,3 |
| FID nâng camera 1 m | 102,2 | **94,6** | 99,4 | 95,5 |
| PSNR vùng đường khi dịch 3 m, so với ảnh thật warp (dB) | 26,11 | 26,66 | **26,72** | 26,65 |
| Trọng số sau mặt đường, 1–10 m (%) | 18,7 | 1,3 | 1,1 | **1,0** |
| Điểm lidar thật, đường 1–10 m, sai >15% (%) | 65,3 | **0,1** | **0,1** | **0,1** |
| Điểm lidar thật, mặt đất ngoài đường 1–10 m, sai >15% (%) | 84,8 | 14,1 | 4,7 | **3,3** |
| PandarGT (không dùng khi train), mặt đất ngoài đường 10–30 m, sai >15% (%) | 46,6 | 3,6 | 2,7 | **2,4** |
| Pixel đường sai >15%, 0–10 m, front / left / right (%) | 45 / 77 / 66 | 0,0 / 0,1 / 0,2 | 0,0 / 0,1 / 0,1 | – |
| Pixel đường sai >15%, trung bình 3 camera, 0–10 / 10–20 / 20–40 m (%) | 62,6 / 55,1 / 41,6 | 0,1 / 3,1 / 3,0 | 0,1 / **2,8 / 2,9** | – |
| Pixel sai khi tắt Gaussian dưới đất (%) | 83 / 92 / 90 | 21 / 12 / 20 | **11 / 10 / 20** | – |
| Độ cao lệch / lệch pháp tuyến bề mặt render, trung vị | 34,7 cm / 62,2° | **1,2 cm** / 4,8° | 1,4 cm / **4,6°** | – |
| Lồi lõm R (chênh độ cao 2 pixel kề nhau, trung vị) | 8,51 cm | **0,27 cm** | 0,33 cm | – |
| Dịch 3 m, 1–30 m: độ sâu sai >15% / độ cao lệch p90 / R | 65,4% / 672 cm / 12,4 cm | 7,6% / 20,9 cm / **0,34 cm** | **2,2% / 9,2 cm** / 0,44 cm | – |
| Lidar render, sai số độ sâu kỳ vọng (L2) | 0,0241 | 0,0191 | **0,0181** | – |
| Lidar render, Chamfer trung vị / độ chính xác ray drop | 2,53 / 0,9475 | **2,39 / 0,9481** | 2,41 / 0,9472 | – |
| Thời gian train (phút, GPU dùng chung) | – | – | 108 | 280 |

**Vì sao chọn `r13` thay vì `r9`.** Hai model gần nhau về trung bình (Bảng 19), nhưng sai theo kiểu khác nhau. `r9` tốt hơn rõ ở đầu cảnh (Bảng 18). Đổi lại, nó sai gần như toàn bộ một dải đường ở vài frame giữa cảnh, do thành phần (3). `r13` không có lỗi sập kiểu này, ít thành phần hơn, train nhanh hơn, và ảnh ngang `r9`. Chúng tôi ưu tiên model không có lỗi sập và dễ giải thích hơn, chấp nhận kém hơn ở đầu cảnh.

**Mức chắc chắn.**
- Đo được: Bảng 17–20; cơ chế ở các điểm 1–3 (tâm Gaussian, lớp đỡ, rò) đo trực tiếp bằng `lane_center_check.py` và `lane_leak_check.py`.
- Suy luận, chưa chứng minh: cơ chế lỗi của (3) ở right_camera dịch phải; lý do `r12` kém `r6` ở đầu cảnh.
- **Chọn model sau khi xem kết quả**, 1 scene, 1 seed. 4 frame đầu là các frame liền nhau, không độc lập. `r13` hơn `r9` chủ yếu vì các frame 10–13 của một camera.

---

## 6. Hạn chế

1. **Một scene, một seed.** Kết quả về độ sâu (lỗi giảm ít nhất 60 lần) lớn hơn nhiều so với độ dao động thường gặp. Còn các chênh lệch nhỏ (PSNR 0,1–0,3 dB, LPIPS 0,001–0,01, FID vài điểm, độ phẳng dưới 1 cm) **chưa được kiểm tra bằng seed khác** (`base_s43`, `r1_s43` chưa chạy). Cỡ dao động gợi ý: `r4`, tức base với MCMC dài hơn, đã chênh base 4 điểm FID nâng camera. Khoảng tin cậy ở Bảng 5b và 9 chỉ gồm dao động giữa các frame.
2. **So nhiều model trên cùng tập eval.** 20 model (gồm `r5` và vòng bổ sung `r6`–`r14`, chạy sau khi đã biết kết quả) được so trên cùng các frame eval. Model chốt `r13` được chọn từ đó **sau khi xem kết quả**, theo tiêu chí dịch làn đặt ra sau vòng cuối, nên chênh lệch nhỏ có thể thiên vị theo hướng tốt.
3. **Chưa so trực tiếp với số trong bảng của bài báo SplatAD.** Bài báo báo cáo trên một tập nhiều scene PandaSet; ở đây mới có scene 084. Điều kiện train giống, nhưng tập đánh giá khác.
4. **Ground truth độ sâu của Bảng 1–3 cùng kiểu với tín hiệu giám sát** (tia camera cắt bản đồ độ cao). Mục 5.9 đã kiểm tra bằng điểm lidar thật và cho cùng kết luận ở mặt đường. Hạn chế còn lại: PandarGT chỉ phủ 3 camera trước; điểm lidar trên vật chuyển động không bị loại.
5. **Đo độ sâu theo khoảng cách, độ phẳng và phép "tắt Gaussian" trên 3/6 camera** (front, left, right). PSNR/SSIM/LPIPS/FID, điểm lidar và trọng số sau mặt đường dùng cả 6 camera; clip có độ sâu trên 6 camera nhưng chỉ cho base, E2, E3.
6. **Ablation chưa đủ.** Thay đổi 3 đã tách riêng (`r1` so với `e2nf`). Vòng bổ sung đã tách (4), (1)+(4), (1)+(2)+(4) (mục 5.11), nhưng chưa có (2) hay (3) đứng riêng. Còn thiếu: "E2 không có loss độ sâu" (nên chưa tách lỗi của e3_nd), điểm giả và neo tắt riêng từng cái (`r5` và `e3` bật cả hai), `r1` không có loss pháp tuyến/dẹt, và `r1` với λ nhỏ hơn.
7. **LPIPS mặt đường của `r1`.** Không tách được bao nhiêu phần tăng là mất vân thật, bao nhiêu là mất vân nhiễu (kim) của base.
8. **Dịch làn ở đầu cảnh.** `r13` vẫn sai 15% pixel đường ở right_camera dịch trái 3 m và 9% ở left_camera dịch phải 3 m trong 4 frame đầu. Góc tệ nhất là 80% (right_camera, frame 1, dịch trái 2 m), dù camera ảo đã tập trong khoảng 0,5–2 m. `r9` sửa tốt đoạn này nhưng có lỗi sập ở frame 10–13 (mục 5.11). Dịch làn chỉ đo trên right_camera và left_camera (front: −3, 0, +3 m trong bộ ảnh). Checkpoint của `r5` không có ở máy. Nhóm run `s0`–`s4` trong `paper_run.py` không chạy, đã được thay bằng vòng bổ sung.
9. **Phụ thuộc SegFormer và lidar.** Mask đường sai, hoặc vùng không có lidar ở bất kỳ frame nào, sẽ cho D\* sai.
10. **Chưa trừ hộp 3D của xe khỏi mask D\*.** docs/02 dự kiến bước này; bản cài chỉ dựa vào mask SegFormer, nên vùng sát chân xe có thể nhận D\* sai.
11. **Tốc độ và thời gian train của vòng cuối không so được** với đợt đầu vì GPU dùng chung.
12. **Phép đo dịch làn của mục 5.11 khác Bảng 14.** Bảng 14 dùng `road_flatness.py`, trung bình theo frame; mục 5.11 dùng `lanecheck/lane_depth_check.py`, tách 4 frame đầu và tính cả pixel không có bề mặt là sai. Hai cách cho cùng kết quả với `r1` (dịch trái 3 m, right_camera: 19,9% theo Bảng 14, trung bình 40 frame theo Bảng 18 khoảng 20%), và với `r13` (3,3% theo Bảng 14; 15,4% × 4 frame + 1,9% × 36 frame ≈ 3,2% theo Bảng 18).

---

## 7. Kết luận

Chúng tôi chỉ ra rằng độ sâu mặt đường gần xe của SplatAD sai nặng do **lớp mặt đường bị rò**, một lỗi metric ảnh không phát hiện được. Giám sát độ sâu dày D\* trên pixel đường của camera, tính từ bản đồ độ cao lidar, sửa gần hết lỗi này: 45–77% pixel sai giảm còn 0,0–1,1%, và kết luận giữ nguyên khi đo bằng điểm lidar thật không dùng khi train.

Trong các thành phần đi kèm:
- **Cần:** loss độ sâu D\* (bỏ nó thì tệ hơn cả gốc). Loss pháp tuyến và dẹt cần nếu muốn mặt đường phẳng (pháp tuyến bề mặt 62° xuống 5°); không cần nếu chỉ cần độ sâu đúng (`r2b`, 55°).
- **Không cần:** không phạt độ đục mặt đường (hút ngân sách Gaussian, làm ảnh kém; nó có ích cho dịch làn xa ở vùng ít quan sát, mục 5.10), điểm giả và neo của E3 (chỉ giúp 4 frame đầu của right_camera dịch 3 m, và đi kèm rò nhiều hơn).
- **Bỏ init dưới đất** luôn bật trong mọi biến thể nên chưa được tách riêng.

**Model chốt của vòng cuối: `r1`** (loss độ sâu + bỏ init dưới đất + pháp tuyến + dẹt, phạt độ đục như gốc). So với base: độ sâu mặt đường, độ kín, độ phẳng, PSNR vùng đường, FID dịch làn và lidar render đều tốt hơn; PSNR toàn ảnh ngang; **LPIPS kém 0,011, vượt ngưỡng đặt trước 0,001**, do mặt đường mịn hơn. Theo tiêu chí dừng đặt trước, vòng thí nghiệm theo kế hoạch kết thúc ở `r1`; `e3` và `e2nf` (model đề xuất ở bản trước) được thay bằng `r1`, và `r5` không đổi kết luận này.

**Model chốt sau vòng bổ sung: `r13`** = `r1` + loss độ rộng Gaussian mặt đường (cả Gaussian dưới mặt đường) + giám sát độ sâu một phía ở camera ảo dịch ngang 0,5–2 m (mục 3.4, 5.11). Lỗi dịch làn của `r1` là báo gần do Gaussian mặt đường quá rộng. Sửa nó thì lộ ra lớp Gaussian dưới đất đang che lỗ của mặt đường, nên cần thêm giám sát ở góc dịch. Kết quả, so với `r1`:
- dịch làn 3 m, 4 frame đầu: 85 → 15% (right_camera dịch trái), 79 → 9% (left_camera dịch phải);
- trung bình 54 góc nhìn: 17 → 8%;
- mặt đất ngoài đường đo bằng điểm lidar thật, 1–10 m: 14 → 5%;
- PSNR ngang, độ sâu ở tư thế thật giữ nguyên (0–10 m: 0,1% pixel sai), pháp tuyến ngang (4,6° so với 4,8°);
- bề mặt ở tư thế thật hơi gồ ghề hơn (R 0,33 so với 0,27 cm), nhưng khi dịch 3 m bám mặt đất tốt hơn (độ cao lệch p90 9 so với 21 cm, độ sâu sai 2,2 so với 7,6%);
- **LPIPS kém thêm** (+0,0148 so với base, `r1`: +0,0110).

Ablation cho thấy cả ba thành phần đều cần. Thành phần thứ tư, phạt Gaussian sâu dưới mặt đường (`r9`), sửa thêm được đầu cảnh nhưng gây lỗi sập ở vài frame giữa cảnh, nên không dùng. `r13` được chọn sau khi đã xem kết quả, trên 1 scene, 1 seed, và vẫn còn yếu ở đầu cảnh (15%, góc tệ nhất 80%).

**Nếu tiếp tục sau này** (không thuộc phạm vi báo cáo), theo thứ tự:
1. `base_s43` và `r13_s43`, để biết chênh lệch LPIPS, FID và các số dịch làn có ngoài nhiễu không.
2. `base` và `r13` trên 10 scene PandaSet mà SplatAD dùng (001 011 016 028 053 063 084 106 123 158), báo cáo 9 scene chưa dùng để chọn model riêng. Đây là điều kiện để kết luận tổng quát; các scene có hướng dịch làn khác nhau nên cũng kiểm tra được kết luận về hướng dịch (mục 5.10, 5.11).
3. Đầu cảnh: mở rộng khoảng dịch của camera ảo (tới 3 m), hoặc cho camera ảo phạt cả báo gần khi lỗi chỉ do Gaussian dưới mặt đường, với tiêu chí đặt trước khi chạy.

---

## Phụ lục A. Siêu tham số

| Tham số | Giá trị |
|---|---|
| λ loss độ sâu, lịch bật | 0,1; bắt đầu bước 1000, tăng tuyến tính tới đủ ở bước 2000 |
| Khoảng D\* dùng khi train | 0,5–40 m; ảnh giảm 1/4 độ phân giải |
| Ô bản đồ độ cao | 0,5 m, phân vị 10%, bán kính 40 m quanh quỹ đạo |
| Dải lớp mặt đường (miễn phạt độ đục, loss hình học) | ±0,3 m; `r1`, `r5` không miễn phạt độ đục, loss hình học vẫn dùng dải này |
| Bỏ init dưới đất | sâu hơn 0,5 m |
| λ dẹt / pháp tuyến / neo | 0,1 / 0,1 / 0,1 (`e2nf`, `r1`–`r3`: neo 0, không điểm giả; `r2b`: tắt cả ba; `r5`: như `e3`) |
| Sàn độ dày, δ Huber | 3 mm, 3 cm |
| Điểm giả | 4 điểm/ô; ô cần ≥ 3 phiếu, ≥ 60% phiếu là đường |
| (1) Loss độ rộng (`r6`+) | λ 0,1; 2 trục lớn ≤ 10 cm; `--e3-extent 0.1 --e3-extent-max 0.10` |
| (2) Độ rộng cả dưới mặt đường (`r8`, `r9`, `r13`) | mọi Gaussian trên ô đường có tâm thấp hơn +0,3 m; `--e3-extent-down True` |
| (3) Phạt Gaussian sâu (`r8`, `r9`; không có trong `r13`) | λ 0,1; sâu hơn 5 cm dưới mặt đất; `--e3-deep 0.1 --e3-deep-margin 0.05` |
| (4) Camera ảo (`r9`, `r12`–`r14`) | λ 0,1; dịch ngang ±U(0,5; 2) m mỗi bước; 1/4 độ phân giải; biên 5%; D\* ≤ 30 m; `--vc 0.1 --vc-min 0.5 --vc-max 2.0 --vc-margin 0.05 --vc-down 4 --vc-every 1` |

## Phụ lục B. Tái tạo kết quả

Toàn bộ quy trình (cài môi trường, tải dữ liệu, mask, train, đo, so sánh, hình) chạy bằng hai lệnh: đợt đầu (5 model) và vòng cuối (5 run). Run `r5` dùng bản mã `road_geometry/` (trước 12/2026 là thư mục `code_r1/`), xem mục "Chạy r5" của README. Xem [server/README.md](../server/README.md).

```bash
python3 ~/splatad_paper/server/paper_run.py run
python3 ~/splatad_paper/server/paper_run.py run --runs final
```

| File kết quả | Nội dung |
|---|---|
| [compare/compare.md](../../server_results/paper_084/compare/compare.md), `compare.csv` | Bảng so sánh đầy đủ |
| [compare/flatness.md](../../server_results/paper_084/compare/flatness.md) | Độ phẳng của bề mặt render khi dịch làn 0–3 m |
| [compare/nvs_check.md](../../server_results/paper_084/compare/nvs_check.md) | Điểm lidar thật, ảnh theo vùng, trọng số sau mặt đường, lidar do model render (mục 5.9) |
| `ckpt_backup/<model>/` | Checkpoint cuối của 10 model (không có optimizer; thiếu `r5`) |
| [paper_084_r5/](../../server_results/paper_084_r5/compare/flatness.md) | Kết quả run `r5` (mục 5.10): `diag/r5`, log, cấu hình |
| [docs/phan_tich_03](phan_tich_03/) | Script phân tích dịch làn (mục 5.10) |
| [clips/README.md](../../server_results/paper_084/clips/README.md), `per_frame_metrics.csv` | Clip 6 camera và số từng frame (base / e2 / e3) |
| [visuals/summary.md](../../server_results/paper_084/visuals/summary.md) | Thống kê mặt đường và Gaussian |
| `visuals/07_video/*.mp4` | Video: ảnh thật \| render \| dịch làn 1, 2 m \| độ sâu (base / e2 / e3) |
| `diag/<model>/verdict.md` | Chẩn đoán từng model |
| [lanecheck/](../lanecheck/) | Vòng bổ sung (mục 5.11), chạy trên server trong `~/splatad_paper/lanecheck`: train `bash train.sh r13`, đo ảnh `bash ev.sh r13`, đo dịch làn `bash lc.sh all r13` / `lc.sh c r13`, bộ ảnh `bash lc.sh fig`, đo bù hình học `bash diag.sh r13` |
| [server_results/lanecheck/out](../../server_results/lanecheck/out/) | Bảng dịch làn từng model (`<model>/summary.txt`, `rows.csv`), tâm Gaussian (`c_<model>`), rò theo loại Gaussian (`l_<model>`) |
| [server_results/lanecheck/eval](../../server_results/lanecheck/eval/) | Ảnh, FID, điểm lidar thật, trọng số sau mặt đường của `r6`–`r14` |
| [server_results/lanecheck/figs](../../server_results/lanecheck/figs/) | 54 góc nhìn × base / r1 / r13 / r9: tấm so sánh, dải ảnh theo mức dịch, ảnh lẻ, thanh màu, `index.csv` |
| [run_config.json](../../server_results/paper_084/run_config.json) | Điều kiện train + commit code |

## Tài liệu tham khảo

1. G. Hess et al., *SplatAD: Real-Time Lidar and Camera Rendering with 3D Gaussian Splatting for Autonomous Driving*, CVPR 2025.
2. A. Tonderski et al., *NeuRAD: Neural Rendering for Autonomous Driving*, CVPR 2024.
3. AutoSplat, <https://arxiv.org/abs/2407.02598>. RoGS, <https://arxiv.org/abs/2405.14342>. TCLC-GS, <https://arxiv.org/abs/2404.02410>. D²GS, <https://arxiv.org/abs/2510.25173>. PGSR, <https://arxiv.org/abs/2406.06521>.
4. E. Xie et al., *SegFormer*, NeurIPS 2021.
