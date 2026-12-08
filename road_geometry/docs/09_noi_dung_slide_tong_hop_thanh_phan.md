# Nội dung slide: tổng hợp các thành phần (mục Phương pháp đề xuất)

Chỉ trình bày phương pháp, chưa đưa kết quả. Cấu hình theo model chốt `r13` (cập nhật 06/12/2026; trước đó là `r1`): `r1` + loss độ rộng Gaussian + camera ảo (docs/03 mục 3.4). Cờ train: `lanecheck/train.sh` (case `r13`).
**Đã vẽ lại trên Canva (06/12/2026), theo `r13`, bằng hình khối gốc của Canva (sửa được):** sơ đồ tổng quan ở slide 10 và slide tổng hợp loss + lịch λ ở slide 19. Hai PNG cũ dưới đây theo `r1`, không còn dùng trên deck: `presentation/figs/pipeline_overview.png`, `presentation/figs/pipeline_timeline.png` (`presentation/make_pipeline_figs.py`).

**Bố cục phần Phương pháp trên deck Canva (slide 10–19):** 10 tổng quan · 11 bản đồ độ cao · 12 làm mượt Gauss · 13 phân đoạn + D\* · 14 loss độ sâu · 15 ý tưởng loss hình học · 16 loss dẹt + pháp tuyến · 17 loss độ rộng (mới) · 18 camera ảo (mới) · 19 hàm loss tổng + lịch λ (mới). Phần Kết quả bắt đầu từ slide 20. Mỗi slide 10–19 có ghi chú thuyết trình trong Canva. Ảnh xuất để kiểm tra: `presentation/export_method_r13/`.

**Slide 10 có thêm khung "hàm loss tổng" ở cuối slide (06/12/2026):** dòng 1 là $\mathcal L=\mathcal L_{\text{SplatAD}}+\lambda(t)(\mathcal L_{\text{depth}}+\mathcal L_{\text{vc}}+\mathcal L_{\text{flat}}+\mathcal L_{\text{normal}}+\mathcal L_{\text{extent}})$, tô màu theo sơ đồ (xanh dương: mục tiêu 1, xanh lá: mục tiêu 2, đỏ cam: λ). Dòng 2 khai triển loss gốc $\mathcal L_{\text{SplatAD}}=0{,}8\,\mathcal L_1+0{,}2\,\mathcal L_{\text{SSIM}}+0{,}1\,\mathcal L_{\text{range}}+0{,}1\,\mathcal L_{\text{los}}+\mathcal L_{\text{int}}+0{,}1\,\mathcal L_{\text{drop}}+\mathcal L_{\text{MCMC}}$, với trọng số lấy từ `config.yml` của bản gốc. $\mathcal L_{\text{range}}$ là độ sâu lidar dọc tia, $\mathcal L_{\text{los}}$ là tia trống trước điểm đo, $\mathcal L_{\text{int}}$ là cường độ, $\mathcal L_{\text{drop}}$ là BCE mất tia, còn $\mathcal L_{\text{MCMC}}=0{,}005\cdot$ độ đục $+\,0{,}001\cdot$ kích thước. Ảnh công thức được tạo bằng `presentation/make_slide10_formula.py` và lưu ở `figs_method_r13/f10_*.png`. Nhãn nhóm và dòng λ(t) là chữ Canva.

**Slide 11 (bản đồ độ cao) được vẽ lại theo hướng ít chữ, nhiều hình (06/12/2026):** bỏ danh sách gạch đầu dòng, thay bằng một dòng phụ đề và bốn thẻ bước nối bằng mũi tên. Mỗi thẻ có hình minh hoạ vẽ bằng hình khối Canva và một dòng chú thích ngắn:
1. Gộp lidar train: dải 40 m quanh quỹ đạo.
2. Chia lưới ô 0,5 m: hình là lưới nhìn từ trên xuống, có điểm lidar rải trên đó, một ô viền đỏ kèm thước "0,5 m". Phân vị 10% và điều kiện ≥ 3 điểm chỉ ghi ở chú thích nhỏ (hình sinh bằng `presentation/make_slide11_card2.py`).
3. Loại ô lệch so với mức chung trong vùng 4,5 m.
4. Lấp ô trống ≤ 3 m rồi lọc Gauss.

Hàng dưới là hai ảnh thật đặt cạnh nhau, nối bằng mũi tên. Bên trái là lidar một lượt quét chiếu lên ảnh, chỉ có vài vạch thưa. Bên phải là lưới ô 0,5 m chiếu lên ảnh (ảnh lưới gốc của user), phủ kín mặt đường. Bản đồ `hm_height` nhìn từ trên xuống đã thử đặt vào chỗ này rồi bỏ. Chi tiết từng bước nằm trong ghi chú thuyết trình. Thao tác Canva được sinh bằng `presentation/make_slide11_canva_ops.py`.

**Slide 12 (phân đoạn mặt đường + D\*) thêm minh hoạ (06/12/2026):** khối 4 gạch đầu dòng bên trái được thay bằng 3 thẻ bước xếp dọc, mỗi thẻ có tiêu đề, một chú thích ngắn và hình vẽ bằng hình khối Canva:
1. Phân đoạn mặt đường: khung ảnh có mặt nạ gốc (xanh nhạt) và phần giữ lại sau khi cắt mép (xanh đậm), một xe đỗ sát mép đường.
2. Kéo tia tìm D\*: nhìn ngang; tia đỏ từ camera cắt bề mặt bản đồ độ cao h(x, y), độ dài tia là D\*; vài tia xanh nhạt khác.
3. Bỏ phiếu ô mặt đường: lưới nhìn từ trên; chấm xanh lá là phiếu "đường", chấm đỏ là phiếu "không phải đường"; ô có đa số phiếu "đường" được tô xanh.

Hai ảnh thật bên phải (mặt nạ SegFormer, bản đồ D\* có thang màu) giữ nguyên. Ghi chú thuyết trình không đổi. Thao tác Canva được sinh bằng `presentation/make_slide12_ops.py`.

---

## Slide 1. Năm thành phần, một nguồn dữ liệu

**Tiêu đề:** Tổng hợp phương pháp: từ dữ liệu train tới SplatAD

**Hình (chiếm gần hết slide):** `pipeline_overview.png`

**Bảng tóm tắt (dưới hình hoặc cột phải):**

| Thành phần | Sửa vấn đề gì | Tác động lên | Khi nào |
|---|---|---|---|
| **Lọc điểm khởi tạo** | Gaussian sinh sẵn nằm ngầm dưới mặt đất | Tập điểm khởi tạo | Bước 0, một lần |
| **Loss độ sâu** | Trọng số rò ra sau mặt đường, độ sâu render bị kéo xa | Độ sâu render ED của pixel đường | Từ bước 1.000 |
| **Loss dẹt + loss pháp tuyến** | Gaussian mặt đường dày, nghiêng | Hình dạng từng Gaussian mặt đường | Từ bước 1.000 |
| **Loss độ rộng** | Gaussian mặt đường quá rộng, khi nhìn chéo (dịch làn) độ sâu báo gần | 2 trục lớn của Gaussian trên ô đường, kể cả Gaussian dưới mặt đường | Từ bước 1.000 |
| **Camera ảo** | Góc dịch làn không có ảnh để giám sát | Độ sâu render ở camera train dịch ngang 0,5–2 m (chỉ phạt báo xa) | Từ bước 1.000 |

**Chữ trên slide (một dòng):**
* Mọi thành phần dùng chung **một bản đồ độ cao** dựng từ lidar train, kết hợp với **mặt nạ đường** từ ảnh. Camera ảo không cần ảnh thật.

---

## Slide 2. Hàm loss tổng và lịch huấn luyện

**Tiêu đề:** Gắn các thành phần vào quá trình train SplatAD

**Công thức tổng:**

$$\mathcal L=\mathcal L_{\text{SplatAD}}+\lambda(t)\big(\mathcal L_{\text{depth}}+\mathcal L_{\text{flat}}+\mathcal L_{\text{normal}}+\mathcal L_{\text{extent}}+\mathcal L_{\text{vc}}\big)$$

```latex
\mathcal L=\mathcal L_{\text{SplatAD}}+\lambda(t)\big(\mathcal L_{\text{depth}}+\mathcal L_{\text{flat}}+\mathcal L_{\text{normal}}+\mathcal L_{\text{extent}}+\mathcal L_{\text{vc}}\big)
```

$$\lambda(t)=0{,}1\cdot\min\!\Big(1,\ \max\!\big(0,\ \tfrac{t-1000}{1000}\big)\Big)$$

```latex
\lambda(t)=0.1\cdot\min\!\Big(1,\max\!\big(0,\tfrac{t-1000}{1000}\big)\Big)
```

* $\mathcal L_{\text{SplatAD}}$: toàn bộ loss gốc của SplatAD (ảnh, lidar, các loss phụ), giữ nguyên.
* $\mathcal L_{\text{depth}}$: trung bình $|\log ED-\log D^*|$ trên pixel đường. Ở slide loss độ sâu, λ(t) được viết bên trong $\mathcal L_{\text{depth}}$; ở đây đưa ra ngoài cho gọn, ý nghĩa không đổi.
* $\mathcal L_{\text{extent}}$: trung bình ReLU(log s − log 10 cm) trên 2 trục lớn của Gaussian ô đường có tâm thấp hơn mặt đất + 0,3 m.
* $\mathcal L_{\text{vc}}$: trung bình ReLU(log ED − log 1,05·D\*) trên pixel đường của camera ảo (camera train dịch ngang ±0,5–2 m, 1/4 độ phân giải).
* Năm loss mới dùng **chung một trọng số và một lịch**.

**Hình:** `pipeline_timeline.png`
**Chú thích:** *Bước 0: khởi tạo đã lọc. Bước 0–1.000: chỉ loss gốc. Bước 1.000–2.000: λ tăng dần. Từ bước 2.000 đến 30.000: λ = 0,1.*

**Vì sao ghép ba thành phần (ý thiết kế, nói hoặc ghi ngắn):**
* **Khởi tạo sạch:** bỏ Gaussian ngầm ngay từ đầu, loss độ sâu không phải tự "dọn" chúng.
* **Loss độ sâu** quyết định mặt đường nằm **ở đâu** dọc tia camera.
* **Loss hình học** quyết định lớp mặt đường có **hình dạng gì**: mỏng và nằm đúng hướng.
* Các loss bổ sung nhau:
  * loss độ sâu chỉ ràng buộc độ sâu trung bình, nhiều cách sắp xếp Gaussian vẫn cho cùng một độ sâu;
  * loss hình học chỉ tác động lên Gaussian đã nằm trong dải ±0,3 m quanh mặt đất, không xử lý trọng số rò ra phía sau;
  * loss độ sâu chỉ có ở góc camera thật; khi dịch làn, Gaussian rộng làm độ sâu báo gần. Loss độ rộng thu nhỏ Gaussian, camera ảo giám sát độ sâu ngay ở góc dịch.
* **Camera ảo chỉ phạt báo xa:** ở góc ảo không có ảnh thật, nên chỉ chặn trường hợp tia lọt qua mặt đường.
* **Bật muộn từ bước 1.000:** để SplatAD dựng cảnh ban đầu từ ảnh và lidar trước, rồi mới ép hình học. Tăng dần để tránh thay đổi đột ngột.

**Những gì không đổi:**
* Kiến trúc, cách render và tốc độ render của SplatAD.
* Chỉ dùng ảnh và lidar của frame train, cộng SegFormer huấn luyện sẵn.

---

## Câu hỏi có thể gặp

* **Vì sao ba loss dùng chung trọng số 0,1 và chung lịch?** Để đơn giản và ít tham số. Đây là lựa chọn ban đầu.
* **Có thêm điểm giả trên mặt đường hay ràng buộc vị trí (loss neo) không?** Đã thử, nhưng không giữ lại trong model chốt.
* **Có phạt Gaussian nằm sâu dưới mặt đường không?** Đã thử (`r9`). Nó sửa thêm đầu cảnh nhưng gây lỗi sập ở vài frame giữa cảnh, nên không giữ.
* **Camera ảo có tốn thêm thời gian train không?** Có: mỗi bước thêm một lần render độ sâu ở 1/4 độ phân giải (`r13` train 108 phút trên GPU dùng chung). Lúc render không đổi.
* **Có thay loss nào của SplatAD không?** Không. Các loss mới được cộng thêm; loss gốc, kể cả phạt độ mờ đục (opacity) của SplatAD, giữ nguyên.
* **Chi phí thêm?** Phần chuẩn bị (mặt nạ, bản đồ, D\*) làm một lần trước khi train. Lúc dùng mô hình (render) không tốn thêm gì.

---

## Lời nói gợi ý (khoảng 1 phút)

Tóm lại, phương pháp của em gồm năm thành phần, cùng dựa trên một bản đồ độ cao dựng từ lidar train và mặt nạ đường từ ảnh.

Trước khi train, em chuẩn bị ba thứ: độ sâu đích D sao cho pixel đường, ô đường cùng pháp tuyến, và tập điểm khởi tạo đã bỏ các điểm nằm sâu dưới đất.

Khi train, Gaussian được khởi tạo từ tập điểm đã lọc. Một nghìn bước đầu chỉ dùng loss gốc của SplatAD để mô hình dựng cảnh. Sau đó em bật dần loss độ sâu, các loss hình học và camera ảo, tới trọng số 0,1 ở bước hai nghìn. Loss độ sâu đặt mặt đường đúng khoảng cách dọc tia. Loss dẹt, pháp tuyến và độ rộng giữ lớp mặt đường mỏng, nằm đúng hướng và không có Gaussian quá rộng. Camera ảo cho mô hình tập nhìn từ làn bên ngay lúc train, chỉ bằng độ sâu.

Mọi thay đổi chỉ nằm ở lúc train. Mô hình đầu ra vẫn là SplatAD, nên cách render và tốc độ render không đổi.
