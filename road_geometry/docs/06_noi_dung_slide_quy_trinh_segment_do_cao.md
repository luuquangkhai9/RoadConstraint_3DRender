# Nội dung chi tiết để làm slide: segment mặt đường và bản đồ độ cao

Số liệu: run `r1`, PandaSet scene 084. Đã đối chiếu với `road_geometry/` và `e2_config.json`. Lời nói cho phần này nằm ở `docs/05_loi_thuyet_trinh_segment_do_cao.md`.

Mỗi trang gồm: **tiêu đề**, **chữ đưa lên slide**, **công thức (LaTeX)**, **hình**, **giải thích** (để hiểu và trả lời, không đưa hết lên slide).

---

## Trang 1. Toàn cảnh quy trình

**Tiêu đề:** Từ ảnh và lidar đến độ sâu đích D\*

**Chữ trên slide (sơ đồ khối):**

```
Ảnh 6 camera (train) ──► SegFormer-B2 ──► Mặt nạ đường ──────┬───────────────┐
                                                             │               │
Lidar (train) ──► Gộp ──► Bản đồ độ cao h(x,y) ──► D* = tia camera cắt h     │
                              │                              │               │
                              │                              ├─► Loss độ sâu ◄┤ chỉ pixel đường, 0,5–40 m
                              │                              └─► Bỏ phiếu ◄───┘ → ô đường
                              ├─► Pháp tuyến mặt đường
                              └─► Lọc điểm khởi tạo dưới đất
```

| Khối | Vào | Ra |
|---|---|---|
| Segment | ảnh 1920 × 1080 | mặt nạ đường 480 × 270 |
| Bản đồ độ cao | điểm lidar train | lưới 170 × 446 ô, mỗi ô 0,5 m |
| D\* | tia camera + bản đồ | độ sâu đích 480 × 270 cho mỗi ảnh |
| Ô đường | D\* + mặt nạ của 240 ảnh | 23.610 ô |

**Giải thích:** hai nhánh độc lập. Bản đồ độ cao **không** dùng mặt nạ; mặt nạ **không** dùng lidar. Chúng chỉ gặp nhau ở bước tính loss và bỏ phiếu ô đường.

---

## Trang 2. Segment mặt đường: 5 bước

**Tiêu đề:** Segment: pixel nào là mặt đường?

**Chữ trên slide:**

| Bước | Làm gì | Thông số |
|---|---|---|
| 1. Thu ảnh | 1920 × 1080 → 1024 × 576, chuẩn hoá ImageNet | nội suy song tuyến |
| 2. Chạy mạng | SegFormer-B2 huấn luyện sẵn trên Cityscapes | 19 lớp, không train lại |
| 3. Lấy nhãn | phóng logits về cỡ gốc, softmax, lấy lớp lớn nhất | giữ lớp `road`, tin cậy ≥ 0,7 |
| 4. Lấy mẫu thưa | mỗi khối 4 × 4 pixel lấy một | còn 480 × 270 |
| 5. Co mép | co mặt nạ 1 ô (≈ 4 pixel ảnh gốc) | bỏ vỉa hè, chân xe |

**Công thức:**

$$M(u)=\Big[\arg\max_c P_c(u)=\text{road}\Big]\ \wedge\ \Big[\max_c P_c(u)\ge 0{,}7\Big]$$

```latex
M(u)=\Big[\arg\max_c P_c(u)=\text{road}\Big]\ \wedge\ \Big[\max_c P_c(u)\ge 0{,}7\Big]
```

$$M'=M\ominus B\quad(B:\text{hình chữ thập }3\times 3)$$

```latex
M' = M \ominus B
```

**Hình:** `server_results/paper_084/01_segment_map/front_camera_40.jpg` (ảnh gốc | phân đoạn | mặt nạ).

**Giải thích:**
- *Vì sao ngưỡng 0,7 và co mép?* Bỏ sót pixel đường thì mất ít giám sát. Nhận nhầm xe thành đường thì mô hình bị ép xe xuống mặt đường. Lỗi sau nặng hơn nên chọn chặt.
- *Co mép (erosion):* một ô chỉ được giữ nếu bốn ô kề bên (trên, dưới, trái, phải) cũng là đường.
- Mặt nạ **không phải nhãn thật**: nó là dự đoán của SegFormer.

---

## Trang 3. Kết quả segment

**Tiêu đề:** 480 mặt nạ, dùng 240 ảnh train

**Chữ trên slide:** tỉ lệ ảnh là mặt đường (trung bình 80 frame):

| Camera | Trước | Trước-trái | Trước-phải | Trái | Phải | Sau |
|---|---|---|---|---|---|---|
| Mặt đường | 42,4% | 41,4% | 33,0% | 29,1% | 25,4% | 35,5% |

- 6 camera × 80 frame = 480 mặt nạ; khi train chỉ dùng 240 ảnh train.
- Dùng cho hai việc: chọn pixel tính loss độ sâu, và bỏ phiếu chọn ô đường.

**Hình:** thêm `01_segment_map/left_camera_40.jpg` để thấy camera bên.

---

## Trang 4. Bản đồ độ cao, bước 1–2: gộp và lọc lidar

**Tiêu đề:** Gộp lidar: từ vài vạch thưa thành mặt đường dày

**Chữ trên slide:**
- Một lượt quét chỉ để lại vài vạch trên mặt đường.
- Đưa mọi lượt quét train về **một hệ toạ độ chung**, bỏ điểm không có phản hồi hợp lệ.
- Giữ điểm cách quỹ đạo lidar ≤ 40 m (tính theo x, y): **3.344.151 điểm**.

**Công thức:**

$$\mathbf p_w=\mathbf R_t\,\mathbf p_l+\mathbf t_t,\qquad \min_{\tau}\ \lVert \mathbf p_w^{xy}-\mathbf o_\tau^{xy}\rVert\le 40\ \text{m}$$

```latex
\mathbf p_w=\mathbf R_t\,\mathbf p_l+\mathbf t_t,\qquad
\min_{\tau}\ \lVert \mathbf p_w^{xy}-\mathbf o_\tau^{xy}\rVert\le 40\ \text{m}
```

Ký hiệu: p_l là điểm trong hệ lidar ở lượt quét t; R_t, t_t là tư thế lidar; o_τ là vị trí lidar ở lượt quét τ.

**Hình:** nửa phải của `visuals/02_lidar_road/front_camera_frame020.png` (vạch lidar thưa). Ô "Depth GT: lidar thật" trong `visuals/05_depth/front_camera_depth_frame020.png` cũng dùng được.

---

## Trang 5. Bước 3: độ cao mỗi ô

**Tiêu đề:** Mỗi ô 0,5 m lấy phân vị 10% của độ cao

**Chữ trên slide:**
- Lưới nhìn từ trên, ô 0,5 × 0,5 m, kích thước 170 × 446 ô (85 × 223 m).
- Ô có **≥ 3 điểm** mới được tính → **52.222 ô**.
- Lấy điểm ở mức thấp 10%, bỏ qua điểm trên xe và cây.

**Công thức:** sắp xếp n điểm trong ô theo độ cao tăng dần

$$z_{(0)}\le z_{(1)}\le\dots\le z_{(n-1)},\qquad z_{\text{ô}}=z_{(m)},\quad m=\lfloor 0{,}1\,(n-1)\rfloor$$

```latex
z_{(0)}\le z_{(1)}\le\dots\le z_{(n-1)},\qquad
z_{\text{cell}}=z_{(m)},\quad m=\lfloor 0.1\,(n-1)\rfloor
```

**Ví dụ (số giả định):** ô có 21 điểm → m = ⌊0,1 × 20⌋ = 2, tức điểm thấp thứ 3. Độ cao sắp xếp: −2,35 (nhiễu); −2,12; **−2,11**; …; −2,05; −1,40; … ; −0,70 (nóc xe). Ô lấy **−2,11 m**: bỏ được điểm nhiễu dưới đất và bỏ được xe.

| Cách lấy | Kết quả ở ví dụ | Vấn đề |
|---|---|---|
| Trung bình | bị kéo lên cao | lẫn xe, cây |
| Thấp nhất | −2,35 m | dính nhiễu dưới đất |
| **Phân vị 10%** | **−2,11 m** | hơi thấp hơn mặt đường thật |

**Giải thích:**
- Ô có ≤ 10 điểm thì m = 0, tức là **vẫn lấy điểm thấp nhất**. Lợi ích chống nhiễu chỉ có ở ô đủ điểm; phần còn lại nhờ bước 4.
- Cái giá: bản đồ thấp hơn trung vị lidar mặt đường **1,18 cm** (đo trên ô đường).

---

## Trang 6. Bước 4–5: bỏ ô sai, lấp chỗ trống

**Tiêu đề:** Làm sạch bản đồ

**Chữ trên slide:**

Với mỗi ô, r là **phân vị 30%** của vùng 9 × 9 ô quanh nó (4,5 × 4,5 m). Bỏ ô nếu:

| Điều kiện | Nghĩa là |
|---|---|
| z − r > 0,3 m | ô cao bất thường: xe đỗ che hết mặt đất |
| r − z > 0,5 m | ô thấp bất thường: nhiễu dưới đất |
| dưới khoảng 30% ô trong vùng 9 × 9 có dữ liệu | ô cô lập, không đủ để so |

→ bỏ **5.624 ô** (10,8%), còn **46.598 ô**.

Ô trống cách ô có giá trị **≤ 3 m**: lấy độ cao của ô gần nhất → **65.462 ô**. Xa hơn 3 m: để trống.

**Công thức:**

$$\text{bỏ ô } j \iff z_j-r_j>0{,}3\ \lor\ r_j-z_j>0{,}5\ \lor\ r_j\ \text{không tồn tại}$$

```latex
\text{remove } j \iff z_j-r_j>0.3\ \lor\ r_j-z_j>0.5\ \lor\ r_j\ \text{undefined}
```

$$z_j\leftarrow z_{k^*},\quad k^*=\arg\min_{k\ \text{hợp lệ}}\lVert j-k\rVert,\quad \lVert j-k^*\rVert\cdot 0{,}5\le 3\ \text{m}$$

```latex
z_j\leftarrow z_{k^*},\quad k^*=\arg\min_{k\in\mathcal V}\lVert j-k\rVert,\quad 0.5\,\lVert j-k^*\rVert\le 3\ \text{m}
```

**Giải thích:**
- *Vì sao phân vị 30% chứ không phải trung vị?* Khi xe che nhiều ô trong vùng, mức 30% vẫn là mặt đất, còn trung vị dễ rơi vào xe.
- *Vì sao ngưỡng trên chặt hơn (0,3 so với 0,5 m)?* Lỗi thường gặp là xe, cây làm ô cao lên.

---

## Trang 7. Bước 6: làm mượt và tra độ cao

**Tiêu đề:** Làm mượt Gauss có trọng số, rồi nội suy

**Chữ trên slide:**
- Lấy trung bình với ô xung quanh, σ = 1 ô = 0,5 m. Ô trống không tính.
- Tra độ cao ở điểm bất kỳ: nội suy song tuyến từ 4 ô gần nhất.

**Công thức:**

$$h_j=\frac{\sum_k G_\sigma(j-k)\,w_k\,z_k}{\sum_k G_\sigma(j-k)\,w_k},\qquad G_\sigma(\Delta)=e^{-\lVert\Delta\rVert^2/(2\sigma^2)},\qquad w_k=\begin{cases}1&\text{ô có độ cao}\\0&\text{ô trống}\end{cases}$$

```latex
h_j=\frac{\sum_k G_\sigma(j-k)\,w_k\,z_k}{\sum_k G_\sigma(j-k)\,w_k},\qquad
G_\sigma(\Delta)=e^{-\lVert\Delta\rVert^2/(2\sigma^2)},\qquad
w_k\in\{0,1\}
```

$$h(x,y)=(1-a)(1-b)\,h_{00}+a(1-b)\,h_{10}+(1-a)b\,h_{01}+ab\,h_{11}$$

```latex
h(x,y)=(1-a)(1-b)h_{00}+a(1-b)h_{10}+(1-a)b\,h_{01}+ab\,h_{11}
```

a, b ∈ [0, 1] là vị trí của điểm giữa 4 tâm ô.

**Ví dụ (một chiều):** trọng số 40% chính nó, 24% mỗi ô kề, 5% mỗi ô cách 2.

| | ô 1 | ô 2 | ô 3 | ô 4 | ô 5 | ô 6 |
|---|---|---|---|---|---|---|
| Trước (m) | −2,10 | −2,10 | −2,10 | −2,06 | −2,06 | −2,06 |
| Sau (m) | −2,100 | −2,098 | −2,088 | −2,072 | −2,062 | −2,060 |

Bậc nhảy 4 cm → chênh lớn nhất giữa hai ô cạnh nhau **1,6 cm**. (Hàng "trước" kéo dài thêm về hai phía.)

**Giải thích:** cái giá là gờ vỉa hè bị làm mờ. σ = 1 ô là lựa chọn ban đầu, chưa so với giá trị khác.

---

## Trang 8. Số ô qua từng bước

**Tiêu đề:** Bản đồ thay đổi thế nào qua từng bước

**Chữ trên slide (biểu đồ cột hoặc phễu):**

| Giai đoạn | Số lượng |
|---|---|
| Điểm lidar trong 40 m | 3.344.151 điểm |
| Ô có ≥ 3 điểm | 52.222 ô |
| Sau khi bỏ ô sai | 46.598 ô |
| Sau khi lấp ≤ 3 m | 65.462 ô |
| Trong đó là ô đường | 23.610 ô |

Lưới có 75.820 ô; bản đồ phủ 86% lưới.

**Hình:** `presentation/figs/hm_height.png`.

---

## Trang 9. Vì sao không dùng một mặt phẳng

Đã có ở trang 11 của pptx hiện tại. Mặt phẳng khớp bằng bình phương tối thiểu trên 23.610 ô đường:

$$\min_{a,b,c}\sum_{j\in\text{đường}}\big(a x_j+b y_j+c-z_j\big)^2$$

```latex
\min_{a,b,c}\sum_{j\in\text{road}}\big(a x_j+b y_j+c-z_j\big)^2
```

| Lệch so với mặt phẳng | Trung vị | Phân vị 90% | Phân vị 99% |
|---|---|---|---|
| cm | 10,0 | 24,2 | 38,9 |

Độ nghiêng mặt đường: trung vị 1,3° (khoảng 2,3 cm mỗi mét), phân vị 90% là 2,5°, phân vị 99% là 4,9°.

**Hình:** góc dưới phải của `visuals/03_road_surface/bev_road_surface.png`.

---

## Trang 10. Tính D\*: tia camera cắt bản đồ

**Tiêu đề:** D\*: độ sâu đích cho từng pixel mặt đường

**Chữ trên slide (4 bước):**
1. Mỗi khối 4 × 4 pixel lấy một tia qua tâm khối (480 × 270 tia mỗi ảnh).
2. Đi dọc tia, thử **256 mốc** từ 0,5 đến 80 m. Mốc sau xa hơn mốc trước khoảng 2%.
3. Lần đầu f đổi từ dương sang ≤ 0 → tia vừa chạm đất trong đoạn đó.
4. **Chia đôi 12 lần** để tìm đúng điểm chạm.

**Công thức:**

$$\mathbf p(s)=\mathbf o+s\,\mathbf d,\qquad f(s)=p_z(s)-h\big(p_x(s),p_y(s)\big)$$

```latex
\mathbf p(s)=\mathbf o+s\,\mathbf d,\qquad f(s)=p_z(s)-h\big(p_x(s),p_y(s)\big)
```

$$D^*=\min\{\,s\in[0{,}5;\,80]\ :\ f(s)=0,\ f\ \text{đổi từ}+\text{sang}-\}$$

```latex
D^*=\min\{\,s\in[0.5,\,80]\ :\ f \text{ changes from } + \text{ to } -\}
```

Tia d được chuẩn hoá để đi 1 đơn vị s = 1 m **độ sâu dọc trục nhìn**, nên s tìm được chính là độ sâu, không phải chiều dài tia.

**Ví dụ (mặt đất phẳng):** camera cao 1,9 m; tia hạ 0,1 m cho mỗi mét độ sâu → f(s) = 1,9 − 0,1 s → **D\* = 19 m**. Trong mốc thử, f đổi dấu ở đoạn quanh 19 m, dài khoảng 0,38 m; chia đôi 12 lần còn **0,1 mm**.

**Sai độ cao gây sai độ sâu bao nhiêu?** Trên mặt phẳng:

$$\frac{\Delta D}{D}=\frac{\Delta h}{h_{\text{cam}}}\approx\frac{1{,}2\ \text{cm}}{190\ \text{cm}}\approx 0{,}6\%$$

```latex
\frac{\Delta D}{D}=\frac{\Delta h}{h_{\mathrm{cam}}}\approx\frac{1.2\ \text{cm}}{190\ \text{cm}}\approx 0.6\%
```

**Điều kiện để pixel được tính loss:** thuộc mặt nạ đường **và** 0,5 < D\* ≤ 40 m.

**Kiểm chứng:** D\* lệch trung vị **0,3–1,4%** so với điểm lidar thật trên đường.

**Hình:** hàng trên của `visuals/04_loss/front_camera_loss_frame020.png` (D\* từ lidar train).

---

## Trang 11. Chọn ô đường bằng bỏ phiếu

**Tiêu đề:** Ô nào là đường? 240 ảnh cùng bỏ phiếu

**Chữ trên slide:**
1. Mỗi tia có 0,5 < D\* ≤ 40 m chạm đất tại một ô.
2. Pixel thuộc mặt nạ đường → ô đó được **1 phiếu đường**; ngược lại → **1 phiếu không**.
3. Ô là đường nếu đủ cả ba: có độ cao, **≥ 3 phiếu đường**, và phiếu đường **≥ 60%** tổng phiếu.

**Công thức:**

$$\text{road}_j=\big[h_j\ \text{tồn tại}\big]\wedge\big[V^{+}_j\ge 3\big]\wedge\left[\frac{V^{+}_j}{V^{+}_j+V^{-}_j}\ge 0{,}6\right]$$

```latex
\text{road}_j=\big[h_j\ \text{exists}\big]\wedge\big[V^{+}_j\ge 3\big]\wedge
\left[\frac{V^{+}_j}{V^{+}_j+V^{-}_j}\ge 0.6\right]
```

**Ví dụ (số giả định):** ô A có 40 phiếu đường, 10 phiếu không → 80%, **là đường**. Ô B có 5 và 15 → 25%, **không**. Ô C có 2 và 0 → thiếu phiếu, **không**.

**Kết quả:** **23.610 ô = 5.902,5 m²**. Trong đó 97,1% có điểm lidar thật cách mặt đất ≤ 15 cm; 675 ô còn lại không có.

**Giải thích:** xe che mặt đường ở một ảnh tạo ra phiếu "không", nhưng các ảnh khác nhìn thấy mặt đường sẽ bù lại. Nhờ đó một ô bị che trong vài frame vẫn có thể được nhận là đường.

---

## Trang 12. Bản đồ dùng vào đâu khi train

**Tiêu đề:** Một bản đồ, bốn cách dùng

| Dùng cho | Công thức | Con số |
|---|---|---|
| **Loss độ sâu** | $L_{depth}=\lambda\cdot\text{mean}\,\lvert\log ED-\log D^*\rvert$ | λ = 0,1; bật từ bước 1.000, tăng dần tới 2.000 |
| **Pháp tuyến** | $\mathbf n=\dfrac{(-\partial_x h,\,-\partial_y h,\,1)}{\lVert\cdot\rVert}$ | tính trên bản đồ làm mượt **thêm một lần** (σ = 1 ô) |
| **Lọc khởi tạo** | bỏ điểm nếu $z<h(x,y)-0{,}5$ | bỏ 139.060 điểm; dùng bản đồ đã lấp kín và nới 60 m |
| **Lớp mặt đường** | giữ Gaussian nếu ở ô đường và $\lvert z-h\rvert\le 0{,}3$ | chỉ Gaussian tĩnh; bản đồ cộng bù 1,18 cm |

```latex
L_{\text{depth}}=\lambda\cdot\operatorname{mean}\left|\log ED-\log D^*\right|
```
```latex
\mathbf n=\frac{(-\partial_x h,\,-\partial_y h,\,1)}{\sqrt{(\partial_x h)^2+(\partial_y h)^2+1}}
```
```latex
\text{drop if } z<h(x,y)-0.5,\qquad \text{road layer: } |z-h(x,y)|\le 0.3
```

**Về phần bù 1,18 cm:** bản đồ dùng cho D\* và cho lọc khởi tạo là bản **chưa bù**; chỉ lớp mặt đường dùng bản **đã bù**. Pháp tuyến không bị ảnh hưởng, vì cộng một hằng số không đổi độ dốc.

**Lưu ý:** bước lọc chỉ áp dụng cho nhóm điểm khởi tạo ngẫu nhiên của SplatAD (`close_points`), không đụng tới điểm khởi tạo từ lidar.

---

## Trang 13. Hạn chế

- Phụ thuộc SegFormer: pixel nhận nhầm là đường sẽ nhận D\* sai.
- D\* không xét vật che; chỉ dựa vào mặt nạ để loại xe.
- Chưa trừ điểm lidar trên xe bằng hộp 3D.
- Mỗi (x, y) một độ cao: không mô tả được cầu vượt.
- Gờ vỉa hè bị làm mờ; bản đồ thấp hơn lidar khoảng 1,2 cm.
- Chưa tính rolling shutter cho D\*.
- Các tham số (0,5 m, 10%, σ = 1 ô, 60%) chưa được so với giá trị khác. Mới có 1 scene.

---

## Bảng tham số (trang dự phòng)

| Nhóm | Tham số | Giá trị |
|---|---|---|
| Segment | mạng | SegFormer-B2 Cityscapes |
| | cỡ vào / ngưỡng / mẫu / co mép | 1024 × 576 / 0,7 / mỗi 4 pixel / 1 ô |
| Bản đồ | bán kính / ô / số điểm tối thiểu | 40 m / 0,5 m / 3 |
| | phân vị độ cao | 10% |
| | lọc ô sai | vùng 9 × 9, phân vị 30%, +0,3 / −0,5 m |
| | lấp / làm mượt | ≤ 3 m / σ = 1 ô |
| D\* | mốc thử / chia đôi / tầm | 256 / 12 / 0,5–80 m |
| | tầm tính loss | 0,5–40 m |
| Ô đường | phiếu | ≥ 3 và ≥ 60% |
| Loss | λ / bước bắt đầu / tăng dần | 0,1 / 1.000 / 1.000 bước |
| Lọc | khởi tạo / lớp mặt đường | 0,5 m / ±0,3 m |

---

## Gợi ý chia số trang

| Thời lượng phần này | Nên dùng trang |
|---|---|
| 3 phút | 1, 2, 5, 10 |
| 5–6 phút | 1, 2, 4, 5, 6 + 7 (gộp), 10, 11 |
| Đầy đủ | 1–13, bảng tham số để dự phòng |
