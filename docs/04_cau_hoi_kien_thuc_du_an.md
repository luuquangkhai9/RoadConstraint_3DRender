# Câu hỏi và kiến thức của dự án

Tổng hợp các câu hỏi kiến thức đã hỏi từ 10/11 đến 07/12/2026, để hiểu dự án đang làm gì: **sửa độ sâu mặt đường của SplatAD trên PandaSet, scene 084**.

- Câu hỏi được sắp theo **chủ đề**, không theo thời gian. Ngày hỏi ghi trong ngoặc; mục không ghi ngày là phần bổ sung để đọc liền mạch. Câu hỏi được viết gọn lại, không chép nguyên văn.
- Câu trả lời là bản **rút gọn và đã đính chính**. Chỗ nào từng trả lời sai được đánh dấu ⚠️ và gom lại ở [mục 9](#9-những-điểm-đã-đính-chính).
- Chỗ chưa được chứng minh được ghi rõ là *giả thuyết* hoặc *chưa kiểm chứng*.
- Các câu hỏi vận hành (ssh, tmux, lỗi chạy, thời gian notebook) không đưa vào.
- Số liệu kết quả: 1 scene, 1 seed, xem [docs/03](03_bao_cao_E2_E3_mat_duong_paper_084.md).
- **Cập nhật 06/12/2026:** model chốt cuối là **`r13`** (`r1` + loss độ rộng Gaussian + camera ảo), chọn sau vòng thí nghiệm dịch làn r6–r14 ([mục 5.6](#56-vòng-dịch-làn-r6r14-và-model-chốt-r13-0612)). Các mục cũ nói "model chốt `r1`" là kết luận của vòng trước, giữ nguyên để đọc lại lập luận.
- **Bổ sung 07/12/2026:** các câu hỏi ngày 03/12 về bản đồ độ cao, mặt nạ, bỏ phiếu ô đường, làm mượt và pháp tuyến (mục 7.9–7.16), điểm giả và Gaussian rộng ở dải sát xe (mục 5.7–5.8), NVIDIA NuRec (mục 8.8–8.9).

## Mục lục

1. [SplatAD và PandaSet](#1-splatad-và-pandaset)
2. [Bài toán: độ sâu mặt đường sai](#2-bài-toán-độ-sâu-mặt-đường-sai)
3. [Độ sâu được render và đánh giá thế nào](#3-độ-sâu-được-render-và-đánh-giá-thế-nào)
4. [Cải tiến E2](#4-cải-tiến-e2)
5. [Cải tiến E3 và các run r](#5-cải-tiến-e3-và-các-run-r)
6. [Khởi tạo Gaussian](#6-khởi-tạo-gaussian)
7. [Segment và bản đồ độ cao mặt đường](#7-segment-và-bản-đồ-độ-cao-mặt-đường)
8. [MCMC, tính công bằng và chỉ số đánh giá](#8-mcmc-tính-công-bằng-và-chỉ-số-đánh-giá)
9. [Những điểm đã đính chính](#9-những-điểm-đã-đính-chính)
10. [Câu hỏi còn mở](#10-câu-hỏi-còn-mở)

---

## 1. SplatAD và PandaSet

### 1.1. SplatAD được train và eval như thế nào? (11/11)

Mỗi sequence PandaSet (khoảng 8 giây, 80 frame, 6 camera) được train thành **một model riêng**.

- **Chia dữ liệu:** với từng cảm biến, 50% số frame rải đều để train, phần còn lại để eval.
- **Khởi tạo:** Gaussian lấy từ điểm lidar, cộng thêm điểm ngẫu nhiên.
- **Mỗi bước train:** lấy một ảnh camera hoặc một lần quét lidar, ghép cảnh tại thời điểm đó, render rồi tính loss.
- **Loss:** 0,8·L1 + 0,2·(1−SSIM) cho ảnh; độ sâu, line-of-sight, cường độ và ray drop cho lidar; cộng regularization của MCMC.
- **Eval:** PSNR/SSIM/LPIPS ở frame eval; sai số lidar; FID ở góc nhìn ngoại suy.

### 1.2. Lane shift (ngoại suy) nghĩa là gì? (11/11)

Dời camera sang ngang **2 m hoặc 3 m** so với đường xe thật đã chạy, giữ nguyên hướng nhìn. Xe chưa từng đi qua đó nên **không có ảnh thật để so**, chỉ đo được FID (tập ảnh render có "trông thật" không).

- **Nội suy:** frame eval nằm giữa các frame train trên cùng quỹ đạo.
- **Ngoại suy:** vị trí hoàn toàn mới. Hình học sai sẽ lộ ra ở đây.

### 1.3. "Chọn những scene" có nghĩa là gì? (11/11)

Scene là một sequence PandaSet (103 scene). Có hai bước: chọn trước các scene **nghi** có vấn đề về người hoặc đường (dựa trên nhãn, chưa train), rồi sau khi train thì **xác nhận** scene nào thật sự render kém ở vùng đó.

### 1.4. Camera trước có lidar solid-state, camera hông nằm trong vùng mù lidar: đúng không? (16/11)

Đúng một phần:

- **Đúng:** PandaSet có Pandar64 (quay 360°, trên nóc) và PandarGT (solid-state, nhìn trước). Pandar64 có vùng mù sát xe, khoảng 4–5 m (ước tính).
- **Cần sửa 1:** SplatAD mặc định **chỉ dùng Pandar64**. PandarGT không được dùng, nên camera trước không được lợi.
- **Cần sửa 2:** **vùng mù di chuyển theo xe, còn mặt đường đứng yên.** Chỗ sát xe ở frame này thường được quét ở frame khác. Vì vậy độ sâu ở đó bị **ràng buộc yếu hơn**, không phải hoàn toàn không có.

### 1.5. PandaSet có nhãn độ sâu thật cho từng pixel không? (18/11)

**Không.** Chỉ có điểm lidar; chiếu một lần quét vào ảnh thì phủ vài phần trăm pixel. Muốn có thêm: **gộp lidar nhiều frame** (mặt đường đứng yên), hoặc dùng **PandarGT** làm phép đo độc lập cho phía trước.

### 1.6. PSNR của ta là NVS hay reconstruction? (26/11)

**NVS** (tổng hợp góc nhìn mới): train và eval là các frame khác nhau. Nhưng là NVS kiểu **nội suy**, vì frame eval nằm xen giữa các frame train. Các FID dịch làn, nâng camera, dịch/xoay xe mới là **ngoại suy**. PSNR trong log train không dùng để so sánh.

### 1.7. Mã chạy trên toàn bộ PandaSet hay một scene? (26/11)

Mới chạy **một scene 084**: cả 80 frame, 6 camera. PSNR/SSIM/LPIPS/FID tính trên 6 camera; độ sâu theo khoảng cách tính trên 3 camera (front, left, right). Vì vậy chưa so trực tiếp được với bảng trong bài báo.

---

## 2. Bài toán: độ sâu mặt đường sai

### 2.1. Bài toán này chính xác là gì? (18/11)

Ảnh RGB đẹp, nhưng ở ảnh độ sâu, mặt đường gần xe (thật ra cách 3–10 m) lại có **mảng sáng**, tức model báo xa hàng chục đến hàng trăm mét.

> **Tái tạo hình học mặt đường vùng gần xe.** Tia camera nhìn xuống đường không dừng ở mặt đường mà lọt qua, lấy độ sâu của thứ ở phía sau.

Hiện tượng gốc gọi là **mơ hồ hình dạng–màu sắc** (*shape–radiance ambiguity*) ở vùng ít kết cấu.

### 2.2. Vì sao ảnh màu đúng mà độ sâu sai? (17–18/11)

- **Loss ảnh chỉ so màu.** Nhựa đường gần như một màu xám, nên nhiều cách xếp Gaussian cho cùng một màu.
- **CNN giải mã bù được màu**, kể cả khi lớp mặt đường mỏng (*suy luận từ kiến trúc*; thí nghiệm tắt Gaussian cho PSNR vùng đường chỉ giảm 0,6–1,4 dB).
- **Loss lidar chỉ tác động dọc tia lidar**, có vị trí và góc khác tia camera.

### 2.3. Vì sao chỗ có điểm lidar rồi mà vẫn sai độ sâu nhiều? (17/11)

Lidar chỉ quyết định **nơi Gaussian bắt đầu**. Sau hàng nghìn bước, chúng có thể không còn ở đó hoặc không đủ đục. Ở model gốc (checkpoint 10 nghìn bước), lớp sát đất gồm các hạt nhỏ (cạnh dài trung vị khoảng 4 cm), **độ đục trung vị chỉ khoảng 0,20**. Khoảng **21–28% trọng số** của tia rơi vào Gaussian dưới đất.

Ngoài ra mặt đường được nhìn rất xiên nên sai số bị phóng to: Δd ≈ Δh · d / h (h: chiều cao camera).

### 2.4. Gaussian dưới đất là nguyên nhân hay triệu chứng? (19/11)

**Triệu chứng.** Tắt chúng đi thì lỗi **nặng hơn** (38–81% lên 93–98% pixel sai), vì tia lọt tiếp tới thứ còn xa hơn. Gốc lỗi là **lớp mặt đường bị rò**, không chặn được tia. Lỗi có cả ở ảnh train, nên không phải lỗi do góc nhìn mới.

### 2.5. Vùng mù lidar có thật sự "hoàn toàn không bị ràng buộc" không? (01/12) ⚠️

Không. Câu đó trong docs/03 **nói quá**: 97,1% ô đường có điểm lidar sát mặt đất từ các frame khác. Cách nói đúng:

> Loss lidar chỉ tác động trên các tia lidar thưa. Trong một frame, vùng sát xe và khe giữa các vòng quét không có tia nào; chúng chỉ được ràng buộc gián tiếp qua các frame khác. Trên tia camera không có giám sát độ sâu trực tiếp.

---

## 3. Độ sâu được render và đánh giá thế nào

### 3.1. Trên một tia có nhiều Gaussian, chọn hạt nào? (18/11)

**Không chọn hạt nào**, mà tính trọng số cho từng hạt:

$$w_i = \alpha_i \prod_{j<i}(1-\alpha_j), \qquad \hat D = \frac{\sum_i w_i z_i}{\sum_i w_i}$$

Đây là **độ sâu kỳ vọng (ED)**, mặc định của gsplat. Vì là trung bình nên vài phần trăm trọng số ở rất xa cũng kéo ED lệch mạnh. Ví dụ: 80% ở 5 m và 20% ở 60 m cho ED = 16 m.

Cách khác là **độ sâu trung vị**: nơi trọng số tích luỹ vượt 50%, ít bị phần ở xa kéo.

### 3.2. Render độ sâu ở camera của frame test là làm thế nào? (18/11)

Model là tập Gaussian cố định. Đặt camera ảo đúng pose và thông số K của frame test (đã có sẵn trong dữ liệu), chiếu Gaussian lên ảnh rồi trộn **khoảng cách z** theo cùng trọng số như trộn màu.

### 3.3. Unbiased depth là gì? (19/11)

ED dùng độ sâu của **tâm** Gaussian. Unbiased depth (theo PGSR) coi mỗi Gaussian dẹt là một mặt phẳng nhỏ rồi lấy **chỗ tia cắt mặt phẳng**.

Ở model gốc, đổi sang cách này **không sửa được lỗi** (0–5 m, camera trái: 73% so với 78% pixel sai). Vậy lỗi nằm ở hình học, không chỉ ở công thức.

### 3.4. Ảnh `road_depth_diagnosis` nói gì? (17/11) ⚠️

Nó xếp mỗi điểm lidar trên đường vào 4 nhóm: đúng, mặt đường trong suốt, Gaussian chắn phía trước, và "ED bị kéo". Trên các điểm có lidar, ở 0–10 m khoảng 70% điểm thuộc nhóm "ED bị kéo", trong khi độ sâu trung vị chỉ lệch khoảng 2%.

Kết luận lúc đó "hình học vẫn tốt, chỉ do cách tính ED" **chưa đủ**: bước chẩn đoán sau (2.3, 2.4) cho thấy mặt đường thật sự bị rò.

### 3.5. Các paper đánh giá độ sâu bằng cách nào? (18/11)

1. So độ sâu render với **lidar chiếu vào ảnh test**: AbsRel, RMSE, δ<1,25.
2. So **lidar render** với lidar thật: trung vị L2, Chamfer (hướng của NeuRAD, SplatAD).
3. So **mesh** với máy quét: Chamfer, F-score (2DGS, PGSR).

Luôn đo trên view không dùng để train.

### 3.6. Metric nào phù hợp với bài toán của ta? (18/11)

PSNR/SSIM/LPIPS **không bắt được lỗi này**. Cần đo riêng **vùng đường**, theo **khoảng cách**: tỉ lệ pixel sai >15%, mảng sáng, độ phẳng, lệch pháp tuyến. Kèm PSNR/LPIPS/FID để chắc rằng sửa hình học không làm ảnh xấu đi.

### 3.7. Các ô trong ảnh chẩn đoán notebook 05 có nghĩa gì? (19/11)

| Ô | Ý nghĩa |
|---|---|
| GT + road mask | Ảnh thật, phần xanh là vùng được chấm |
| ED | Độ sâu model render |
| ED, underground OFF | Tắt Gaussian dưới đất rồi render lại |
| Unbiased depth | Giao điểm tia với mặt phẳng Gaussian |
| Accumulated opacity | Tia bị chặn bao nhiêu |
| Opacity share from underground | Phần trọng số rơi xuống dưới đất |

---

## 4. Cải tiến E2

### 4.1. E2 gồm những gì? (19/11, 30/11)

| # | Thay đổi | Cách làm |
|---|---|---|
| 1 | **Loss độ sâu D\*** | Phạt khi độ sâu render khác độ sâu mặt đường tính từ lidar |
| 2 | **Bỏ điểm khởi tạo dưới đất** | Xoá điểm ngẫu nhiên thấp hơn mặt đất quá 0,5 m |
| 3 | **Không phạt độ đục mặt đường** | Miễn phạt cho Gaussian cách mặt đất ≤ 0,3 m |

Vòng cuối cho thấy thay đổi 3 **không cần và làm ảnh kém đi**, nên `r1` bỏ nó (model chốt cuối `r13` cũng không dùng).

### 4.2. Cải tiến 1 hoạt động thế nào? (19/11)

1. Gộp lidar train, dựng bản đồ độ cao mặt đường h(x, y).
2. Với mỗi pixel đường, D\* là nơi tia camera cắt bản đồ đó.
3. Chỉ giữ pixel thuộc mask đường, 0,5 < D\* ≤ 40 m.
4. Phạt độ lệch giữa độ sâu render và D\*.

### 4.3. Phạt của cải tiến 1 dùng gì? (19/11)

**L1 trên log độ sâu:**

$$\mathcal L_{depth} = \lambda(t)\cdot\frac{1}{|\Omega|}\sum_{p\in\Omega}\left|\log \hat D(p) - \log D^*(p)\right|$$

- **Log:** phạt sai số **tương đối**, nên tập trung vào vùng gần. Cùng lệch 1,5 m, ở 3 m bị phạt 0,41, ở 30 m chỉ 0,05.
- **L1:** ít bị vài pixel D\* sai kéo lệch hơn L2.
- **Vì sao sửa được rò:** ∂ED/∂wᵢ tỉ lệ với (zᵢ − ED). Khi ED quá xa, loss giảm trọng số phần nằm sau và tăng phần mặt đường.

### 4.4. λ(t) là gì? (19/11)

Mức coi trọng của loss độ sâu theo bước train: bằng 0 trước bước 1.000, tăng tuyến tính tới **0,1** ở bước 2.000, rồi giữ nguyên. Chờ 1.000 bước để cảnh có hình dạng thô; tăng dần để Gaussian không bị giật mạnh.

### 4.5. "Ép mặt đường trong suốt" là gì? (25/11)

Là khoản **phạt độ đục** có sẵn của MCMC: $\lambda_o \cdot \frac1N\sum_i \text{opacity}_i$, λₒ = 0,005. Nó kéo **mọi** Gaussian về trong suốt. Ở mặt đường gần như không có lực nào chống lại, nên model chọn nhiều lớp mờ thay vì một lớp đục (*giả thuyết hợp lý, phù hợp với độ đục đo được*).

### 4.6. Bỏ điểm khởi tạo dưới đất có phải sai lầm không? (30/11)

- **Nếu chỉ làm mỗi việc đó: có.** Run E0′ (10 nghìn bước) có 95–98% pixel sai, tệ hơn gốc (35–81%), vì mất lớp chặn phía sau.
- **Khi có D\*: chưa biết.** Kết quả tốt, nhưng mọi run có D\* đều bỏ điểm, nên chưa có run giữ điểm để so (xem [mục 10](#10-câu-hỏi-còn-mở)).

---

## 5. Cải tiến E3 và các run r

### 5.1. Ý tưởng ban đầu: coi đường là mặt phẳng, thêm lidar giả, ép Gaussian dẹt. Có hợp lý không? (25/11)

Đúng hướng, nên **bổ sung cho E2** và chỉnh 4 chỗ:

1. **Không dùng một mặt phẳng.** Sai trung vị 10 cm, p90 24 cm; dùng bản đồ độ cao.
2. **Dẹt và neo chưa đủ.** Phải có loss ép độ sâu, nếu không mặt đường vẫn mờ.
3. **Neo mềm**, không đóng băng vị trí.
4. **Độ dày có sàn** (3 mm), không đặt bằng 0.

### 5.2. E3 gồm những gì?

E3 = E2 + 4 thành phần, áp lên Gaussian tĩnh trên ô đường, cách mặt đất ≤ 0,3 m:

| Thành phần | Tác dụng |
|---|---|
| **Điểm giả** (2.694 điểm) | Phủ ô đường không có lidar sát đất |
| **Loss dẹt** | Trục mỏng nhất về sàn 3 mm |
| **Loss pháp tuyến** | Gaussian nằm song song mặt đường |
| **Neo mềm** (Huber, δ = 3 cm) | Kéo Gaussian về mặt đường |

### 5.3. Các run có nghĩa gì? (01/12)

Một **run** là một lần train với một bộ cài đặt. Nhóm `r` đổi từng thứ để tìm vì sao sửa được độ sâu mà ảnh kém đi.

| Run | Cấu hình |
|---|---|
| `base` | SplatAD gốc |
| `e2` | Thay đổi 1 + 2 + 3 |
| `e2nf` | `e2` + loss dẹt + loss pháp tuyến |
| `e3` | `e2nf` + điểm giả + neo |
| `e3_nd` | `e3` bỏ loss độ sâu |
| **`r1`** | `e2nf` bỏ thay đổi 3: model chốt vòng trước (01/12) |
| `r2` | `e2nf`, miễn phạt độ đục chỉ trên ô đường |
| `r2b` | `r2` bỏ loss dẹt và pháp tuyến |
| `r3` | `r2` + MCMC tới bước 25.000 |
| `r4` | `base` + MCMC tới bước 25.000 (đối chứng của `r3`) |
| `r5` | `r1` + điểm giả + neo (tức `e3` nhưng vẫn phạt độ đục). Chạy bổ sung sau khi đã chốt `r1`; **không thay `r1`** |
| `r6` … `r14` | Vòng dịch làn (06/12), xem [mục 5.6](#56-vòng-dịch-làn-r6r14-và-model-chốt-r13-0612) |
| **`r13`** | `r1` + loss độ rộng (cả Gaussian dưới mặt đường) + camera ảo: **model chốt cuối** |

### 5.4. Kết quả và kết luận chính

| | base | e2nf | **r1** | r2b | r4 |
|---|---|---|---|---|---|
| Pixel sai >15%, 0–10 m, front / left / right (%) | 45 / 77 / 66 | 0,1 / 0,1 / 0,3 | **0,0 / 0,1 / 0,2** | 0,2 / 0,1 / 0,2 | 47 / 79 / 65 |
| PSNR ↑ (dB) | 24,17 | 23,95 | 24,19 | 23,93 | **24,20** |
| LPIPS ↓ | 0,262 | 0,287 | 0,273 | 0,270 | **0,257** |
| Lệch pháp tuyến bề mặt render (°) ↓ | 62,2 | 5,4 | **4,8** | 55,0 | 62,1 |

- **Loss D\* đi kèm mọi run sửa được độ sâu.** `e3_nd` (bỏ D\*) hỏng hẳn.
- **Loss dẹt + pháp tuyến** làm bề mặt phẳng: `r2b` không có chúng thì lệch 55°.
- **Thay đổi 3 là nguyên nhân chính làm ảnh kém.** Bỏ nó (`r1`), PSNR về ngang gốc.
- **MCMC dài hơn không sửa độ sâu** (`r4`).
- **Điểm yếu của `r1`:** LPIPS tăng 0,011 (ngưỡng 0,010) do mặt đường quá mịn; right_camera dịch làn 3 m còn 20% pixel sai (mục 5.5).
- **`r5` (điểm giả + neo trên nền `r1`) không thay `r1`:** PSNR ngang (24,22 so với 24,19), FID dịch 3 m thấp hơn 1,9 (chưa biết có ngoài nhiễu không), nhưng LPIPS tăng 0,017, trọng số sau mặt đường 3,9% (`r1` 1,3%, ngưỡng 3%), pháp tuyến lệch 7,3° (`r1` 4,8°), và right_camera dịch 3 m vẫn sai 17,6%. Đầy đủ: [docs/03](03_bao_cao_E2_E3_mat_duong_paper_084.md) mục 5.10.

### 5.5. Vì sao `r1` kém `e3` ở right_camera khi dịch làn, còn left và front lại tốt? (01/12)

**Do hướng dịch, không phải do bản thân right_camera.** Scene 084 chỉ đo dịch sang **trái**. Ở góc gốc, `r1` còn tốt hơn `e3` ở right_camera (2,3% so với 2,8%); nó chỉ kém dần khi dịch xa.

| Dịch trái 3 m (xấp xỉ) | front | left | right |
|---|---|---|---|
| Điểm đường mà chính camera đó từng thấy khi train | 99% | 100% | **25%** |
| Hướng nhìn lệch so với ảnh train gần nhất, trung vị | 8° | 7° | **35°** |

Dịch sang trái làm lộ dải 0–3,4 m bên phải xe. Dải này chiếm 75% pixel đường của right_camera, mà chính nó mới thấy khoảng 1% khi train. Ở dải đó `r1` có 249 Gaussian/m², `e3` có 439.

- **4 frame đầu cảnh:** neo + điểm giả giúp nhiều (`r1` 85,7% → `r5` 33,4%).
- **36 frame còn lại:** lợi thế của `e3` (5,9%; `r5` 15,8%) đi cùng **miễn phạt độ đục** (thay đổi 3), không phải neo. Chênh `r5` − `e3` ngoài nhiễu (+9,9 điểm, 7,2 đến 13,0); chênh `r1` − `e2nf` thì chưa (+3,8, −3,1 đến +9,4).
- ~~*Suy luận, chưa chứng minh:* Gaussian thưa và to ở dải ít được thấy làm bề mặt nhô lên.~~ Đã đo (06/12): đúng là do Gaussian rộng, nhưng cơ chế khác. Độ sâu kỳ vọng lấy theo **tâm** Gaussian; Gaussian mặt đường rộng (~42 cm, đầu cảnh ~2 m) có tâm lệch về phía camera ~0,6 m, nên độ sâu báo **gần** hơn thật. Xem mục 5.6.
- ~~*Chưa kiểm chứng:* nếu dịch sang phải thì left_camera sẽ là camera yếu.~~ Đã kiểm chứng (06/12): `r1` dịch phải 3 m, left_camera sai 78,7% ở 4 frame đầu, đối xứng với right_camera khi dịch trái.

### 5.6. Vòng dịch làn r6–r14 và model chốt `r13` (06/12)

Thêm 4 thành phần, thử từng tổ hợp trên nền `r1`. Đo Bad₁₅ ở 54 góc nhìn (3 camera, một số frame eval chọn sẵn, dịch −3 đến +3 m; danh sách ở docs/03 Bảng 19), độ sâu tham chiếu D\* dựng từ lidar eval. Chi tiết: [docs/03](03_bao_cao_E2_E3_mat_duong_paper_084.md) mục 5.11, Bảng 17–19.

| # | Thành phần | Ý chính |
|---|---|---|
| (1) | Loss độ rộng | Phạt 2 cạnh lớn nhất của Gaussian mặt đường (±0,3 m) vượt quá 10 cm |
| (2) | Loss độ rộng cho cả Gaussian dưới mặt đường | Áp (1) cho mọi Gaussian trên ô đường thấp hơn +0,3 m |
| (3) | Phạt Gaussian nằm sâu | Phạt độ đục của Gaussian sâu hơn mặt đường 5 cm |
| (4) | Camera ảo | Dịch camera ngang 0,5–2 m, chỉ phạt khi độ sâu render xa hơn 1,05·D\* (pixel đường, D\* ≤ 30 m) |

Các run: `r6` = `r1`+(1); `r7` = `r6` + neo; `r8` = `r6`+(2)(3); `r9` = `r8`+(4); `r10`, `r11` = biến thể của `r8`; `r12` = `r6`+(4); **`r13` = `r6`+(2)+(4)**; `r14` = `r1`+(4).

Những gì học được:
- **(1) đổi chiều lỗi:** `r6` hết lỗi báo gần nhưng chuyển sang báo **xa**: ~11,5 nghìn Gaussian rộng nằm ~1 m dưới mặt đường (độ đục 0,84) chiếm 17–49% trọng số. (2) dọn lớp này.
- **(3) gây lỗi sập:** `r9` sửa đầu cảnh tốt nhất nhưng ở right_camera dịch −3 m, frame 10–13, sai 99,9% (các run không có (3): ~4,8%).
- **(4) là phần sửa chính khi dịch làn.** Trung bình 54 góc nhìn: base 67,9%, `r1` 16,6%, `r9` 8,3%, **`r13` 7,8%**.
- Frame eval 13 sai ~57% ở **mọi** model, nhiều khả năng do vật che thật, không phải lỗi phương pháp.

Vì sao chọn `r13`: Bad₁₅ dịch làn thấp nhất, không có lỗi sập như `r9`, PSNR 24,20 (ngang gốc). Đánh đổi: LPIPS 0,277 (+0,015 so với gốc, vượt ngưỡng 0,01); FID dịch / xoay xe nhỉnh hơn gốc một chút. Còn yếu: 4 frame đầu cảnh (right_camera dịch trái 3 m: 15,4%). Ở tư thế thật, `r13` giữ được kết quả của `r1` (`lanecheck/diag.sh`): Bad₁₅ 0–10 m 0,1%, θ 4,6° (`r1` 4,8°), R 0,33 cm (`r1` 0,27, hơi gồ ghề hơn). Khi dịch 3 m, bề mặt bám mặt đất tốt hơn `r1` (độ cao lệch p90 9 so với 21 cm).

### 5.7. Điểm giả của E3 có sửa được lỗi dịch làn của `r1` không? Vì sao thêm vào lại tệ hơn? (03/12)

**Phần lớn là không.** Thí nghiệm đúng cho câu này là `r5` = `r1` + điểm giả + neo. Right_camera, dịch trái 3 m, Bad₁₅:

| | e3 | r1 | r5 |
|---|---|---|---|
| Trung bình 40 frame | **9,1%** | 19,9% | 17,6% |
| 4 frame đầu | 38,6% | 85,7% | **33,4%** |
| 36 frame còn lại | **5,9%** | 12,6% | 15,8% |

- `r5` tốt hơn `r1` 2,4 điểm, nhưng khoảng tin cậy 95% là −13,9 đến +5,7, tức **chưa khẳng định được**. Phần giúp được chỉ nằm ở 4 frame đầu.
- Vùng đó **thiếu góc nhìn camera, không thiếu lidar**: 97,1% ô đường đã có lidar thật, nên chỉ có 2.694 điểm giả trên 675 ô.
- **Cái giá, `r1` → `r5`:** trọng số sau mặt đường 1,3% → 3,9% (ngưỡng 3%); phép thử tắt Gaussian dưới đất 21 / 12 / 20% → 42 / 37 / 46% (front / left / right); pháp tuyến 4,8° → 7,3°; LPIPS +0,006. Cặp `e2nf` → `e3` cho cùng xu hướng.

**Vì sao tệ hơn: chưa biết chắc.** Điểm giả và neo **luôn bật cùng nhau** ở `e3` và `r5`. Kiểm tra mọi `e2_config.json` (16 run): chưa có run nào chỉ bật điểm giả hoặc chỉ bật neo. Code đã cho tách (`--e3-pseudo true`, `--e3-anchor 0`).

*Giả thuyết, chưa kiểm chứng:* nghi **neo** hơn. 2.694 điểm giả quá ít để làm hỏng cả mặt đường, còn neo kéo mọi Gaussian mặt đường về bản đồ độ cao suốt quá trình train. Ở chỗ bản đồ lệch, neo giằng co với loss ảnh và loss độ sâu; model có thể bù bằng thêm lớp Gaussian, nên rò nhiều hơn và pháp tuyến trộn lệch hơn.

### 5.8. Vì sao Gaussian mặt đường của `r1` ở dải sát xe bị rộng, và loss dẹt sao không chặn được? (03/12)

Đo trực tiếp trên checkpoint (CPU, đoạn giữa cảnh). Số trong bảng là phần độ đục do Gaussian lớp mặt đường có **độ trải ngang đường σₓ > 10 cm** chiếm:

| Model | Dải trái 3,4–7 m (left_camera nhìn rõ) | Dải phải 0–3,4 m (sát xe) | Bad₁₅ right_camera dịch trái 3 m, 36 frame sau |
|---|---|---|---|
| r2b | 0,3% | 1,5% | 4,4% |
| e2 | – | 1,9% | 4,4% |
| r2 | 1,4% | 3,5% | 5,0% |
| r3 | – | 3,3% | 5,9% |
| e3 | 1,3% | 2,7% | 5,9% |
| e2nf | 1,9% | 5,0% | 8,9% |
| **r1** | 5,3% | **19,5%** | **12,6%** |

- **Thứ hạng khớp** với thứ hạng lỗi. Ở `r1`, Gaussian dài nhất (p99) có σₓ ≈ 33 cm.
- **Hai cặp chỉ khác một yếu tố:**
  - `r2b` → `r2` (thêm loss dẹt + pháp tuyến): 1,5 → 3,5%, lỗi 4,4 → 5,0%.
  - `r2` → `r1` (phạt độ đục cả trên mặt đường): 3,5 → 19,5%, lỗi 5,0 → 12,6%.
  - Vậy **phạt độ đục là yếu tố chính**: ép model dùng ít Gaussian, mỗi hạt phải trải rộng để phủ diện tích.
- **Vì sao không camera train nào phạt được:** dải sát xe chỉ được camera trước và sau nhìn, và nhìn **dọc đường**. Kéo dài ngang đường nằm trong mặt phẳng ảnh của các camera này, nên loss độ sâu và loss ảnh không thấy sai.
- **Loss dẹt chỉ phạt độ dày** (trục mỏng nhất > 3 mm), không phạt chiều dài. Gaussian vừa mỏng vừa dài vẫn có loss dẹt bằng 0.
- Đã loại trừ **Gaussian lơ lửng**: ở mọi model gần đây, phía trên mặt đất 15 cm gần như không có Gaussian tĩnh nào (độ đục > 0,02).

Cơ chế "độ sâu lấy theo tâm, tâm gần camera được trộn trước nên độ sâu bị kéo ngắn" lúc đó (03/12) mới là suy luận. Ngày 04/12 phép đo tâm đã xác nhận (mục 5.5, 5.6), và loss độ rộng của `r6`/`r13` là cách sửa trực tiếp cho chỗ hở "không phạt chiều dài".

---

## 6. Khởi tạo Gaussian

### 6.1. Ta bỏ mọi điểm ngẫu nhiên hay chỉ điểm dưới đường? (30/11)

Chỉ bỏ **một phần**. Scene 084 có 4.448.076 Gaussian khởi tạo:

| Nhóm | Vị trí | Xử lý |
|---|---|---|
| Điểm lidar | Theo lidar thật, tối đa 2 triệu điểm tĩnh | Giữ nguyên như code gốc |
| `far_points` (300.000) | Ở xa, nửa trên | Giữ |
| `close_points` (300.000) | Rải trong hộp cảnh, z từ −25 đến 25 m | Bỏ **139.060** điểm thấp hơn mặt đất > 0,5 m (khoảng 3% tổng số) |

Bỏ điểm chỉ đổi **điểm xuất phát**. Trong lúc train MCMC vẫn có thể đưa Gaussian xuống dưới đất.

### 6.2. Vậy phần đường chỉ khởi tạo từ lidar thật và điểm giả? (30/11)

**Gần đúng.** Áp đảo là lidar thật, nhưng trong lớp ±0,3 m vẫn còn khoảng 500–560 điểm ngẫu nhiên (*ước tính bằng mô phỏng*). Điểm giả **chỉ có ở E3 và `e3_nd`**; `r1` không dùng.

Vì sao lọc ở 0,5 m chứ không phải 0 m? Bản đồ có sai số vài cm, nên chừa khoảng an toàn.

### 6.3. Điểm giả có phải "lidar giả" không? (30/11)

Không. Không có tia lidar nào được mô phỏng và nó không vào loss lidar. Nó chỉ là **chỗ đặt Gaussian ban đầu**: x, y chia đều trong ô; z lấy từ bản đồ độ cao (+1,2 cm); màu lấy từ ảnh camera.

### 6.4. Ô chỉ có 1 điểm lidar, sao không rắc thêm 3 điểm? (30/11)

Đó là lựa chọn **cho đơn giản, chưa thử nghiệm**. Có 1.196 ô chứa 1–3 điểm. Bù thêm có lẽ ít tác dụng: các ô thưa cách quỹ đạo trung vị khoảng 29 m, còn lỗi nặng ở 0–10 m; `e2nf` không có điểm giả mà vẫn ngang E3 ở 0–10 m.

Điểm yếu thật: code đếm **mọi** điểm lidar train, trong khi khởi tạo chỉ lấy mẫu tối đa 2 triệu điểm, nên vài ô "có lidar" có thể trống lúc khởi tạo.

---

## 7. Segment và bản đồ độ cao mặt đường

### 7.1. Quy trình segment mặt đường (01/12)

1. Thu ảnh 1920×1080 về 1024×576, chuẩn hoá ImageNet.
2. **SegFormer-B2 (Cityscapes)**, không train lại; phóng logits về cỡ gốc, lấy softmax.
3. Giữ pixel có lớp `road` và độ tin cậy ≥ 0,7.
4. Lấy mẫu mỗi khối 4×4 một điểm (480×270).
5. Co mask 1 ô để bỏ mép.

Kết quả: 480 mask (6 camera × 80 frame); khi train chỉ dùng mask của 240 ảnh train.

### 7.2. Quy trình dựng bản đồ độ cao (01/12)

| Bước | Làm gì |
|---|---|
| 1 | Gộp mọi scan lidar train về hệ world |
| 2 | Giữ điểm cách quỹ đạo ≤ 40 m (3.344.151 điểm) |
| 3 | Chia ô 0,5 × 0,5 m; ô có ≥ 3 điểm lấy **phân vị 10%** của z (52.222 ô) |
| 4 | Bỏ ô cao hơn lân cận 0,3 m hoặc thấp hơn 0,5 m, và ô bị cô lập (bỏ 5.624 ô) |
| 5 | Lấp ô trống bằng ô gần nhất, tối đa 3 m (thành 65.462 ô) |
| 6 | Làm mượt Gauss σ = 1 ô |
| 7 | Tra độ cao bằng nội suy song tuyến |

Bước này **không dùng mask**. Lấy phân vị thấp để bỏ xe và cây phía trên.

### 7.3. D\* và ô đường tính thế nào? (01/12)

- **D\*:** đi dọc tia **p**(s) = **o** + s·**d**, tìm lần đầu f(s) = p_z − h(p_x, p_y) đổi từ dương sang ≤ 0 (256 mốc từ 0,5 đến 80 m), rồi chia đôi 12 lần.
- **Ô đường:** mỗi tia của 240 ảnh train bỏ phiếu cho ô nó rơi vào. Cần ≥ 3 phiếu "đường" và tỉ lệ ≥ 60%. Kết quả: 23.610 ô (5.902,5 m²).
- **Pháp tuyến:** chuẩn hoá của (−∂h/∂x, −∂h/∂y, 1).

### 7.4. Ô không có điểm lidar thì độ cao lấy ở đâu? (30/11)

Mượn từ **ô hợp lệ gần nhất** (≤ 3 m), rồi làm mượt. Trong 675 ô nhận điểm giả, khoảng cách mượn trung vị là 0,5 m, xa nhất 1,1 m (tính tới ô có điểm lidar sát đất). "Không có lidar" ở đây nghĩa là không có điểm nào **cách mặt đất ≤ 15 cm**; ô vẫn có thể có điểm cao hơn.

### 7.5. Làm mượt bằng bộ lọc Gauss có trọng số là gì? (30/11)

Mỗi ô lấy trung bình của chính nó và các ô xung quanh, ô gần tính nhiều, ô xa tính ít:

$$h_j=\frac{\sum_k G_\sigma(j-k)\,w_k\,z_k}{\sum_k G_\sigma(j-k)\,w_k}$$

**"Có trọng số":** wₖ = 1 nếu ô có độ cao, 0 nếu trống, để ô trống không kéo lệch kết quả.

Ví dụ bậc nhảy 4 cm giữa hai ô kề nhau: sau khi làm mượt (σ = 1 ô) chỉ còn 1,6 cm. Cái giá: gờ lề đường bị làm mờ.

### 7.6. "Độ lệch chuẩn 1 ô" là gì? (30/11)

σ là **tầm ảnh hưởng** của mỗi ô. Độ to của ô cách k lần σ là e^(−k²/2): 1; 0,61; 0,14; 0,01. Với σ = 1 ô (0,5 m), mỗi ô gần như chỉ trộn với vùng 1 m quanh nó. Nó **không phải** độ gồ ghề của mặt đường.

### 7.7. Nếu σ = 0,5 ô thì tính thế nào? (30/11)

Mỗi ô dài bằng 2σ, nên dùng e^(−2²/2), e^(−4²/2)…

| Đóng góp của mỗi ô (một chiều) | σ = 0,5 ô | **σ = 1 ô** | σ = 2 ô |
|---|---|---|---|
| Chính nó | 78,7% | **40%** | 20% |
| Cách 1 ô | 10,6% | **24%** | 18% |
| Cách 2 ô | 0,03% | **5%** | 12% |
| Bậc nhảy 4 cm còn lại | 3,1 cm | **1,6 cm** | chưa tính |

σ = 1 ô là lựa chọn ban đầu, **chưa so với giá trị khác**.

### 7.8. Quy trình này có hạn chế gì? (01/12)

Phụ thuộc SegFormer; D\* không xét vật che (chỉ mask loại); chưa trừ hộp 3D của xe; mỗi (x, y) chỉ một độ cao (không có cầu vượt); mép vỉa hè bị làm tròn; `r1` chưa tính rolling shutter.

### 7.9. Mô tả bản đồ độ cao trên slide có đúng code không? (03/12)

Đối chiếu với `build_ground_map` ([ground_probe.py:52-95](../code_r1/splatad_tools/ground_probe.py)), các ý cần sửa:

- **40 m** đo **theo phương ngang (x, y)** tới vị trí lidar ở các frame.
- **Ô cần ít nhất 3 điểm.** Phân vị 10% không tự loại được nóc xe: ô chỉ có điểm nóc xe đỗ sẽ ra độ cao nóc xe. Bước lọc ô lệch mới loại nó.
- **Lọc ô lệch:** cửa sổ **9 × 9 ô = 4,5 × 4,5 m** (khoảng ±2 m quanh ô), không phải bán kính 4,5 m. Mốc là phân vị 30% của cửa sổ. Bỏ ô cao hơn mốc **quá 0,3 m** hoặc thấp hơn **quá 0,5 m**, và ô có cửa sổ quá trống.
- **Lấp ô trống chỉ trong 3 m**, không lấp toàn bộ.
- Kết quả là **một** lưới h(x, y), ô 0,5 m, tra giữa các ô bằng nội suy song tuyến.
- Có thêm bản `hm_full` (lấp kín, nới thêm 60 m mỗi phía), **chỉ** dùng để lọc điểm khởi tạo ngẫu nhiên dưới đất.

### 7.10. Vì sao mốc lọc ô lệch là phân vị 30%? (03/12)

**Lựa chọn theo kinh nghiệm, chưa thử độ nhạy.** Mốc phải nằm trên mặt đất dù vùng quanh có nhiều vật cản:
- **Không lấy trung vị (50%):** ô lệch trong phố chủ yếu là ô **cao** (xe đỗ, tường, bụi cây). Khi hơn nửa cửa sổ là ô cao, trung vị rơi lên nóc xe. Với 30%, mốc vẫn nằm trên đất nếu ô cao chiếm dưới khoảng 70%.
- **Không lấy thấp hơn (min, 5–10%):** vài ô nhiễu dưới đất đủ kéo mốc xuống, rồi ô đất bình thường bị coi là "cao hơn 0,3 m". Trên dốc hay mép vỉa hè (~15 cm), mức càng thấp càng lệch.
- Ngưỡng lệch nhau (+0,3 / −0,5 m) cùng lý do: loại ô cao chặt hơn ô thấp.

Chi tiết code: ô trống được gán 10⁶ nên luôn xếp trên cùng. Phân vị 30% của 81 ô chỉ hữu hạn khi có ít nhất 25 ô có dữ liệu; nếu không, ô bị loại vì "cô lập". Ở vùng thưa, mốc thực chất là phân vị cao hơn 30% trên các ô có dữ liệu (ví dụ 40 ô có dữ liệu thì mốc ở khoảng phân vị 60%).

### 7.11. Sao không segment trước rồi chỉ dựng lưới trên vùng đường? (03/12)

Làm được (DHGS, RoGS chỉ dùng điểm lidar mặt đường), nhưng dự án chọn ngược lại: dựng bản đồ từ **toàn bộ lidar**, rồi dùng mặt nạ ở bước loss và bỏ phiếu ô đường. Lý do:
1. **Bản đồ còn dùng để lọc điểm khởi tạo dưới đất** ở cả vỉa hè, dưới xe đỗ, bãi đất, không riêng lòng đường.
2. **Lỗi mặt nạ không lọt vào hình học.** Gắn nhãn cho điểm lidar phải chiếu vào ảnh: lidar và camera khác vị trí (vật che khác nhau), lệch hiệu chỉnh và thời gian ở mép, SegFormer cũng nhận nhầm. Vài điểm thân xe mang nhãn "đường" đủ làm sai độ cao ô.
3. **Mặt nạ cố tình làm chặt** (tin cậy ≥ 0,7, co mép) nên bị thủng ở mép, bóng, vạch sơn. Lưới chỉ từ vùng đó sẽ nhiều ô trống ngay trên đường.
4. **Nhãn đường trên lưới vẫn có**, đặt ở cuối: bước bỏ phiếu gộp 240 ảnh (mục 7.12).

Đây là lập luận thiết kế, **chưa có thí nghiệm so sánh**.

### 7.12. Mỗi ảnh một lưới khác nhau thì bỏ phiếu ô đường thế nào? (03/12)

**Chỉ có một lưới**: lưới world của bản đồ độ cao (ô 0,5 m, gốc (x₀, y₀) cố định). Ảnh không có lưới riêng; bước bỏ phiếu đổi pixel sang ô world rồi mới cộng ([splatad_e2.py:423-450](../code_r1/splatad_tools/splatad_e2.py)):

$$\mathbf p(u)=\mathbf o_i + D^*(u)\,\mathbf d(u),\qquad c(u)=\Big(\big\lfloor \tfrac{p_x-x_0}{s}\big\rfloor,\ \big\lfloor \tfrac{p_y-y_0}{s}\big\rfloor\Big)$$

- Pixel có mặt nạ đường cộng 1 phiếu "đường" cho ô c(u); pixel mặt đất khác cộng 1 phiếu "khác". Chỉ xét D\* trong 0,5–40 m.
- Ô đường khi $V_\text{đường}\ge 3$ và $V_\text{đường}\ge 0{,}6\,(V_\text{đường}+V_\text{khác})$.
- Khớp được giữa các ảnh vì mọi camera có tư thế trong cùng hệ world với lidar: cùng một mảng đường rơi vào cùng ô, bất kể camera nào, frame nào.
- Giới hạn: sai tư thế có thể đẩy điểm ở mép đường sang ô bên cạnh (hai ngưỡng dùng để chặn); ở xa, ô nhận ít phiếu hơn.
- Kết quả không chỉ để hiển thị: ô đường chọn **Gaussian mặt đường** cho loss dẹt và pháp tuyến (Gaussian tĩnh, trên ô đường, |z − h| ≤ 0,3 m).

### 7.13. Mặt nạ "co mép" là co thế nào, bao nhiêu? (03/12)

Thứ tự trong [road_masks.py](../code_r1/splatad_tools/road_masks.py), cấu hình chạy thật `conf 0,7`, `ds 4`, `erode 1`:
1. Ở ảnh gốc: pixel là đường khi lớp lớn nhất là `road` **và** xác suất ≥ 0,7.
2. Mỗi khối 4 × 4 lấy **một pixel ở vị trí (2, 2)** (không lấy đa số), ra lưới 480 × 270.
3. `binary_erosion` một lần, phần tử chữ thập 3 × 3: ô chỉ giữ nhãn đường nếu nó và 4 ô kề trên, dưới, trái, phải đều là đường.

**Co đúng 1 ô ≈ 4 pixel ảnh gốc** ở mọi đường biên (mép đường, chân xe, viền lỗ bên trong). Lỗ to thêm 1 ô mỗi phía, nên mặt nạ "bị thủng". `border_value=1` nên **mép khung ảnh không bị co**, giữ được đường sát xe ở mép dưới.

Ra mét thì tuỳ khoảng cách: ngang khoảng 4·Z/f_x; dọc đường lớn hơn nhiều, khoảng 4·Z²/(h·f_y) (h: chiều cao camera). Lý do co: bỏ sót vài pixel đường chỉ mất ít giám sát, còn nhận nhầm chân xe là đường thì D\* sai sẽ ép vật đó xuống mặt đường. Mức 0,7 và 1 ô **chưa thử độ nhạy**.

### 7.14. Sao lấy mẫu mỗi khối 4 × 4 mà không dùng từng pixel? (03/12)

Tốn hơn 16 lần mà gần như không thêm thông tin:
1. **SegFormer vốn thô:** ảnh vào 1024 × 576, mạng xuất ở 1/4 (khoảng 256 × 144), rồi phóng lại. Mỗi dự đoán thật phủ khoảng 7–8 pixel ảnh gốc.
2. **D\* đổi rất chậm** giữa pixel kề nhau (bản đồ ô 0,5 m, đã làm mượt). D\* thưa rồi nội suy lên độ phân giải render cho kết quả gần như nhau.
3. **Bộ nhớ GPU:** D\* của mọi ảnh train giữ trên GPU suốt quá trình train. Từng pixel khoảng 1,5 GB cho 240 ảnh, khối 4 × 4 khoảng 95 MB. Mỗi tia còn phải dò 256 mốc + 12 lần chia đôi.

Đổi lại mép mặt nạ thô đi tối đa khoảng 4 pixel, nhưng mép vốn đã bị co 1 ô. Con số 4 **chưa so với từng pixel**.

### 7.15. Ký hiệu trong công thức làm mượt; Δ là gì? (03/12)

Công thức ở mục 7.5, viết đủ:

$$h_j=\frac{\sum_k G_\sigma(j-k)\,w_k\,z_k}{\sum_k G_\sigma(j-k)\,w_k},\qquad G_\sigma(\Delta)=e^{-\lVert\Delta\rVert^2/(2\sigma^2)}$$

| Ký hiệu | Nghĩa |
|---|---|
| j | ô đang tính độ cao mới |
| k | từng ô xung quanh j, kể cả chính j |
| z_k | độ cao ô k **trước** khi làm mượt (sau phân vị 10%, lọc, lấp) |
| h_j | độ cao ô j **sau** khi làm mượt |
| w_k | 1 nếu ô k có độ cao, 0 nếu trống |
| **Δ = j − k** | chữ Hy Lạp **delta**, độ lệch vị trí giữa hai ô tính bằng số ô (Δx, Δy); ô kề phải Δ = (1, 0) |
| ‖Δ‖² | Δx² + Δy²; ô chéo bằng 2 |
| σ | độ rộng chuông Gauss, 1 ô = 0,5 m |

- Trọng số G theo khoảng cách: chính nó 1; kề cạnh 0,61; kề chéo 0,37; cách 2 ô 0,14; cách 3 ô 0,01.
- **Mẫu số** cộng đúng các trọng số đã dùng ở tử số, nên kết quả là trung bình thật. Hằng số 1/(2πσ²) của phân phối Gauss bị triệt tiêu, không cần.
- **Ví dụ có ô trống:** z = (−2,10; −2,10; **−2,10**; trống; −2,06) cho h_j ≈ −2,097 m. Nếu bỏ w (coi ô trống = 0 m) thì ra −1,585 m, sai 51 cm.
- Ô j trống thì vẫn trống: làm mượt không tự tạo độ cao.
- **Một chiều và hai chiều:** theo một trục, trọng số là 40% / 24% / 5% / 0,4% (cách 0 / 1 / 2 / 3 ô). Trên lưới thật, trọng số là **tích hai trục**: ô giữa chỉ **16%**, ô kề cạnh 10%, ô chéo 6%; vùng 3 × 3 ô chiếm khoảng 78%. Hình `presentation/figs/hm_smooth.png` là bản một trục, nên khi đặt cạnh bảng 3 × 3 phải ghi rõ "theo một trục".

### 7.16. Sau khi làm mượt, mặt đất và pháp tuyến ra sao? Pháp tuyến tính và tra thế nào? (03/12)

**Ô lưới chỉ lưu một con số:** độ cao tại tâm ô. Làm mượt chỉ phân lại các con số cho các ô kề gần nhau hơn; vị trí ô không đổi.

**Mặt đất không phải các tấm phẳng nằm ngang** (kiểu bậc thang). Mặt đất là mặt **nối giữa các tâm ô** (nội suy song tuyến), nên đoạn nối hai ô có độ cao khác nhau thì nghiêng. Ví dụ bậc 4 cm (mục 7.5):

| Cặp ô | 1–2 | 2–3 | 3–4 | 4–5 | 5–6 |
|---|---|---|---|---|---|
| Chênh cao sau làm mượt | 0,2 cm | 1,0 cm | 1,6 cm | 1,0 cm | 0,2 cm |
| Góc nghiêng | 0,2° | 1,1° | 1,8° | 1,1° | 0,2° |

Trước làm mượt, cả bậc dồn vào một chỗ (nghiêng 4,6°, còn lại 0°). Đường dốc đều thật thì giữ nguyên độ dốc, vì trung bình đối xứng của một đường thẳng vẫn là chính nó.

**Pháp tuyến từng ô** (`normal_grid`, [splatad_e2.py:344-354](../code_r1/splatad_tools/splatad_e2.py)):
1. Lấp tạm ô trống bằng ô gần nhất, chỉ để đạo hàm không hỏng ở rìa.
2. Làm mượt **thêm một lần** (σ = 1 ô) để đạo hàm bớt nhiễu.
3. Độ dốc bằng hiệu hai ô hai bên chia 1 m: ∂h/∂x ≈ (h_phải − h_trái)/1 m, tương tự cho y.
4. $\mathbf n=(-\partial_x h,\ -\partial_y h,\ 1)\,/\,\sqrt{(\partial_x h)^2+(\partial_y h)^2+1}$. Dạng này là tích có hướng của hai vector tiếp tuyến (1, 0, ∂h/∂x) và (0, 1, ∂h/∂y). Góc nghiêng = arctan√((∂ₓh)² + (∂ᵧh)²).
5. Ô trống ban đầu nhận NaN (không dùng).

Ví dụ: ô trái −2,10 m, ô phải −2,08 m, trên/dưới bằng nhau thì n ≈ (−0,020; 0; 1,000), nghiêng 1,1°.

**Tra pháp tuyến tại điểm (x, y):** nội suy song tuyến từ 4 tâm ô gần nhất rồi chuẩn hoá lại:

$$\tilde{\mathbf n}=(1-a)(1-b)\,\mathbf n_{00}+a(1-b)\,\mathbf n_{10}+(1-a)b\,\mathbf n_{01}+ab\,\mathbf n_{11},\qquad \mathbf n_\text{road}=\tilde{\mathbf n}/\lVert\tilde{\mathbf n}\rVert$$

Vì vậy pháp tuyến không nhảy đột ngột khi đi qua ranh giới ô.
- **Khi đánh giá θ (theo pixel):** tra n_road tại **điểm mặt đất thật** g = o + D\*·d, không tại điểm model render ra (điểm render có thể rò xuống dưới đất hay ra xa), rồi so với pháp tuyến render trộn theo alpha ([road_flatness.py:50-62](../code_r1/splatad_tools/road_flatness.py)).
- **Khi train (theo Gaussian):** tra n_road tại tâm (xᵢ, yᵢ) của từng Gaussian mặt đường, so với trục mỏng nhất: $L_\text{normal}=\frac1N\sum_i\big(1-|\mathbf n_i^\top\mathbf n_\text{road}(x_i,y_i)|\big)$.

---

## 8. MCMC, tính công bằng và chỉ số đánh giá

### 8.1. MCMC của SplatAD chạy bao nhiêu bước? (01/12)

| | Thêm/dời Gaussian đến bước | Tổng số bước |
|---|---|---|
| Bài báo SplatAD | Không ghi; nói dùng cùng siêu tham số với 3DGS-MCMC | 30.000 |
| 3DGS-MCMC (code gốc) | 25.000 | 30.000 |
| **Code SplatAD công bố** | **15.000** | 30.001 |

Trong code: bắt đầu sau bước 500, cứ 100 bước một lần; nhiễu vị trí chạy ở mọi bước. Nên viết trong báo cáo: *"dùng mặc định của code neurad-studio"*, không viết "như bài báo".

### 8.2. 3DGS-MCMC và code SplatAD khác gì? (01/12)

Thuật toán gần như một, khác vài con số:

| | 3DGS-MCMC | Code SplatAD |
|---|---|---|
| Ngừng thêm/dời | 25.000 | 15.000 |
| Phạt độ đục | 0,01 | 0,005 |
| Phạt kích thước | 0,01 | 0,001 |
| Trần Gaussian | Người dùng đặt | 5 triệu |
| Loss | Ảnh | Ảnh + lidar |

Điểm ngẫu nhiên cũng lệch: bài báo ghi 60.000, code dùng 300.000 + 300.000.

### 8.3. Điều kiện train có giống SplatAD không? (26/11)

- **Đợt Kaggle:** 10.001 bước, trần 3 triệu, **khác** bài báo.
- **Đợt server ("chế độ bài báo"):** 30.001 bước, trần 5 triệu, độ phân giải tăng dần ở bước 3.000 và 6.000, theo code công bố.
- Learning rate vị trí: phụ lục nói cố định, code giảm 1,6e-4 → 1,6e-6; ta theo code.

Không trộn số của hai đợt.

### 8.4. Dùng lidar gộp nhiều frame có phải ăn gian so với SplatAD không? (01/12)

**Không, về dữ liệu.** SplatAD cũng gộp mọi scan lidar train để khởi tạo và dùng chúng trong loss. Ta không thêm điểm lidar nào, chỉ biến chúng thành độ sâu dày trên tia camera. Phải nói rõ khi so sánh:

- Dùng thêm **SegFormer** đã huấn luyện sẵn.
- Giả định mặt đất tĩnh và mỗi (x, y) một độ cao.
- D\* khi chấm cùng kiểu với D\* khi train (khác frame). Đã kiểm tra thêm bằng PandarGT, không model nào dùng khi train: sai >15% ở đường 1–10 m từ **34,8% xuống 0,0%** (`r1`).

### 8.5. Bốn nhóm chỉ số đánh giá (01/12)

**Độ sâu mặt đường ↓** (3 camera; D\* khi chấm dựng từ lidar eval)

$$\mathrm{Bad}_{15}=\frac1{|\Omega|}\sum_{p\in\Omega}\mathbf 1\!\left[\frac{|\hat D-D^*|}{D^*}>0.15\right],\qquad \mathrm{Far}_{1.5}=\frac1{|\Omega|}\sum_{p\in\Omega}\mathbf 1\!\left[\hat D\ge1.5D^*\right]$$

**Chất lượng ảnh** (6 camera): PSNR ↑, SSIM ↑, LPIPS ↓.

$$\mathrm{PSNR}=-10\log_{10}\!\left(\frac{1}{3HW}\|\hat I-I\|_2^2\right)$$

**Hình học Gaussian ↓** (trung vị trên Gaussian mặt đường): độ dày $t_i=\min(\mathbf s_i)$; lệch pháp tuyến $\theta_i=\arccos|\mathbf n_i^\top\mathbf n_{road}|$; khoảng cách $d_i=|z_i-h|\,n_z$; số Gaussian sâu dưới đất > 0,5 m.

**Góc nhìn ngoại suy ↓** (6 camera): dịch làn 2 m, 3 m; nâng 1 m; dịch xe ±2 m; xoay xe ±0,5 rad; đo bằng FID.

$$\mathrm{FID}=\|\mu_r-\mu_g\|_2^2+\mathrm{Tr}\!\left(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\right)$$

### 8.6. Lệch pháp tuyến từng Gaussian hay của bề mặt render? (01/12)

Hai phép đo khác nhau:

| | Từng Gaussian | Bề mặt render |
|---|---|---|
| Đo trên | Từng hạt mặt đường | Từng pixel mặt đường |
| base | 61,4° | 62,2° |
| e2 | 63,3° | 52,9° |
| e3 | 1,2° | 5,9° |
| r1 | chưa có trong bảng báo cáo | **4,8°** |

Cặp **62° → 4,8°** là của **bề mặt render**, công thức:

$$\mathbf n(p)=\frac{\sum_i w_i\mathbf n_i}{\|\sum_i w_i\mathbf n_i\|},\qquad \theta(p)=\arccos|\mathbf n(p)^\top\mathbf n_{road}(p)|$$

### 8.7. Các hướng liên quan trong tài liệu (18/11)

Lấy từ abstract và trang tóm tắt, **cần đọc lại trước khi trích dẫn**:

| Nhóm | Method |
|---|---|
| Mô hình riêng cho mặt đường | AutoSplat, HUGSIM, DHGS, RoGS, ReconDreamer++ |
| Giám sát độ sâu dày | D²GS, TCLC-GS |
| Ràng buộc hình học chung | DeSiRe-GS, StreetSurfGS |
| Sửa cách render độ sâu | PGSR |

Ba đề xuất ban đầu: **P1** (prior hình học Gaussian mặt đường, thành E3), **P2** (độ sâu dày trên tia camera, thành E2), **P3** (độ sâu không lệch, không ưu tiên vì không sửa được lỗi rò). Chi tiết ở [docs/02](02_de_xuat_cai_tien_splatad_mat_duong.md).

### 8.8. NVIDIA Omniverse NuRec xử lý mặt đường thế nào? (03/12)

Theo tài liệu chính thức (trang "Scaling Neural Reconstruction" và Configuration, cập nhật 13/11/2026). NuRec **không có loss độ sâu riêng cho mặt đường**; nó dựa vào cách biểu diễn, khởi tạo và ràng buộc hình dạng:
1. **Lớp Gaussian riêng cho đường** (bên cạnh background, dynamic_rigid, dynamic_deformables; trời dùng cubemap).
2. **Khởi tạo lớp đường từ đỉnh của mesh mặt đất dựng bằng lidar.** Từ bản 26.09 mesh dựng theo lưới nhìn từ trên xuống (BEV); trước đó tam giác hoá Delaunay. Có `z_offset` nếu gốc toạ độ xe không nằm trên mặt đất.
3. **Hai loss hình dạng:** *road distortion loss* (phạt phương sai độ cao và độ xoay trong lớp đường) và *z-scale loss* (phạt độ dày theo z vượt ngưỡng; tài liệu không cho giá trị). Có phân đoạn ngữ nghĩa để chỉ áp cho Gaussian thật sự là đường.
4. **Độ sâu:** chỉ ghi chung "geometry supervised by LiDAR"; không có giám sát độ sâu dày trên tia camera.
5. Case study Li Auto (không phải mặc định của NuRec) thêm loss mặt phẳng + pháp tuyến và "Virtual View Sampling" (chiếu lidar và ảnh sang góc dịch ngang làm nhãn giả).

| | NuRec | Đề tài |
|---|---|---|
| Hình học mặt đường từ lidar | Mesh, dùng để **khởi tạo** | Bản đồ độ cao, dùng để **giám sát** |
| Ràng buộc hình dạng | Phương sai độ cao + xoay; độ dày z | Độ dẹt; pháp tuyến theo độ dốc cục bộ; (r13) độ rộng |
| Độ sâu mặt đường | Lidar chung | D\* cho từng pixel đường |
| Lớp đường riêng | Có | Không; chọn Gaussian theo ô đường và độ cao |

Theo mô tả, cả hai loss của NuRec **không giới hạn chiều dài** Gaussian theo mặt đường, nên không suy ra được NuRec có tránh được lỗi Gaussian rộng như `r1` (mục 5.8) hay không. Đây là tài liệu sản phẩm, không có công thức hay trọng số; nếu trích dẫn thì ghi "tài liệu kỹ thuật NVIDIA NuRec".

### 8.9. Đã có thí nghiệm nào đo độ sâu render mặt đường của NuRec chưa? (03/12)

**Chưa tìm thấy công bố nào.** Những gì có đều đo thứ khác:
- **Tài liệu NuRec:** dịch làn là dịch camera (thường 1–4 m, xa hơn thì giảm chất lượng); kiểm bằng PSNR và xem ảnh. Li Auto báo PSNR, FID, sai số lidar (MAE).
- **Instant LiDAR (NVIDIA, arXiv 2611.32042):** so NuRec với SplatAD bằng hình học **lidar** render toàn cảnh (Chamfer CD ↓, F-score 5 cm ↑, bán kính 3–100 m), 6 clip mỗi bộ dữ liệu:

  | | NuRec (CD / F@5) | SplatAD (CD / F@5) |
  |---|---|---|
  | Waymo | 0,141 / 0,641 | 0,216 / 0,417 |
  | PAI (nội bộ) | 0,229 / 0,513 | 0,336 / 0,352 |

  Phát hiện xe (CenterPoint) trên lidar render của NuRec: AP 0,445 ở góc gốc, 0,247 khi dịch 3 m. Không có số đo riêng cho mặt đường.
- **Instant NuRec (NVIDIA, arXiv 2607.14203):** AbsRel / δ1 trên camera trước Waymo, chỉ ở pixel có lidar chiếu vào (thưa), chỉnh tỉ lệ từng frame bằng bình phương tối thiểu (che sai số thang đo). Bảng này **không có NuRec gốc**, chỉ có các mô hình feed-forward. NuRec gốc chỉ có ở bảng lidar trên dữ liệu nội bộ (CD 0,204). Dịch làn chỉ có hình minh hoạ.

**Chưa ai đo cho NuRec:** độ sâu dày chỉ trên mặt đường, vùng sát xe, độ sâu ở góc dịch làn (không có ảnh hay lidar thật để so; đề tài dùng tia cắt bản đồ độ cao từ lidar eval), pháp tuyến mặt đường.

Dùng cho slide: được nói "chưa có đánh giá công khai về độ sâu render mặt đường, nhất là khi dịch làn". **Không** kết luận NuRec tốt hay kém hơn đề tài về độ sâu đường. Nếu nhắc số Chamfer thì ghi rõ là lidar toàn cảnh. Phần phụ lục của hai bài arXiv mới đọc qua bản tóm tắt.

---

## 9. Những điểm đã đính chính

| Từng nói | Đúng là |
|---|---|
| Hình học mặt đường tốt, chỉ ED sai (17/11) | Mặt đường bị rò; chỉ đổi công thức độ sâu (unbiased) không sửa được |
| Gaussian dưới đất là gốc lỗi | Chỉ là triệu chứng |
| Vùng sát xe hoàn toàn không bị ràng buộc | Bị ràng buộc gián tiếp qua các frame khác |
| `e3_nd` hỏng vì Gaussian bị ép thành tấm mỏng | Chưa rõ; E0′ không có loss hình học cũng hỏng y như vậy |
| E3 là bản tốt nhất | `r1` tốt hơn theo số liệu hiện có |
| `r1` là model chốt cuối | Đúng ở vòng 01/12; sau vòng dịch làn (06/12) model chốt là `r13` |
| Mặt đường ở dải ít được thấy nhô lên vì Gaussian thưa, to (giả thuyết 01/12) | Gaussian rộng là đúng, nhưng lỗi đến từ độ sâu lấy theo tâm Gaussian (mục 5.6) |
| Lỗi dịch làn của `r1` vì thiếu neo nên tâm Gaussian lệch độ cao vài cm (lần trả lời đầu 03/12) | Phép đo tâm (04/12): phần độ cao bằng 0, toàn bộ sai số là phần **ngang**; `r5` có neo vẫn lỗi. Yếu tố chính làm Gaussian rộng là phạt độ đục (mục 5.8) |
| Scene 084 được chọn nhờ thống kê 103 scene | Chưa tìm được tài liệu xác nhận |
| Chỉ lọc điểm dưới đất trong 40 m quanh quỹ đạo | Bản đồ lọc phủ gần cả hộp cảnh |
| Điểm lidar được giữ hết | Code gốc chỉ lấy tối đa 2 triệu điểm tĩnh |
| Train "như bài báo" | Train "như code tác giả công bố" |
| LPIPS kém vì thiếu Gaussian cho cây, xe | Đúng một phần; phần `r1` còn tăng nằm ở mặt đường |
| Ô lấp trong ví dụ thành −2,08 m | −2,088 m |

## 10. Câu hỏi còn mở

Chưa có thí nghiệm trả lời (tính đến lúc viết file này):

1. Giữ điểm dưới đất khi đã có D\* thì tốt hay xấu hơn? (`e2_keep`)
2. `e3_nd` hỏng do bỏ điểm hay do loss hình học? (`e3_nd_keep`)
3. SplatAD + độ sâu lidar gộp chiếu thẳng vào ảnh (không bản đồ, không mask) đạt tới đâu? Baseline này cần để tách "thêm giám sát" khỏi "thiết kế của ta".
4. Điểm giả và neo, cái nào có tác dụng? (`r5` đã chạy nhưng bật cả hai trên nền `r1`, nên chưa tách được từng cái)
5. `r1` với MCMC 25.000 bước so với `r4` ra sao?
6. Kết quả có giữ được ở seed khác và nhiều scene không?
7. Giảm λ dẹt/pháp tuyến có trả lại vân mặt đường (LPIPS) không?
8. ~~Dịch sang **phải** thì left_camera có yếu như right_camera hiện nay không, và Gaussian thưa, to có thật là nguyên nhân mặt đường nhô lên?~~ Đã trả lời (06/12), mục 5.5 và 5.6.
9. Mở rộng camera ảo (dịch tới 3 m, thêm mẫu ở đầu cảnh) có sửa được 4 frame đầu của `r13` không?
10. Các câu 5–7 ở trên giờ cần làm lại với `r13` thay cho `r1`.
