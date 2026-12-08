# Nội dung slide: loss độ sâu (mục Phương pháp đề xuất)

Phần này chỉ trình bày phương pháp, chưa đưa kết quả thực nghiệm. Mã: `road_geometry/splatad_tools/splatad_e2.py` (`depth_log_l1`, `E2.target`, `E2.depth_loss`).
Hình: `presentation/figs/dl_ray_weights.png`, `presentation/figs/dl_inputs.png` (dựng bằng `presentation/make_depthloss_figs.py`).
Hình `presentation/figs/dl_before_after.png` (so độ sâu render của gốc với E2) để dành cho mục Kết quả.

---

## Slide 1. Vì sao cần loss độ sâu

**Tiêu đề:** Vì sao cần giám sát độ sâu trên tia camera

* SplatAD tính độ sâu của mỗi pixel bằng trung bình có trọng số độ sâu các Gaussian dọc tia: ED = Σ wᵢ zᵢ / Σ wᵢ.
* Nếu lớp Gaussian mặt đường bị "rò", một phần trọng số lọt xuống các Gaussian nằm sau hoặc dưới mặt đường. Chỉ cần 20% trọng số ở xa là ED đã bị kéo từ 5 m lên 16 m.
* Loss ảnh không phát hiện được lỗi này, vì màu của nhiều Gaussian được pha trộn nên ảnh vẫn có thể đúng. Loss lidar sẵn có cũng không đủ, vì lidar chỉ quét vài vạch thưa và nhìn từ vị trí khác camera.
* Ý tưởng: giám sát độ sâu **ngay trên tia camera**, ở mọi pixel mặt đường, bằng độ sâu đích D\* lấy từ bản đồ độ cao.

**Hình:** `dl_ray_weights.png`
**Chú thích:** *Số minh hoạ: trọng số dọc một tia camera. Trái: mặt đường bị rò, ED lệch xa D\*. Phải: mục tiêu của loss, trọng số dồn về mặt đường.*

```latex
ED=\frac{\sum_i w_i z_i}{\sum_i w_i},\qquad w_i=\alpha_i\prod_{j<i}(1-\alpha_j)
```

---

## Slide 2. Công thức loss độ sâu

**Tiêu đề:** Loss độ sâu: kéo độ sâu render về D\*

**Công thức:**

$$\mathcal L_{\text{depth}}=\lambda(t)\cdot\frac{1}{|\Omega|}\sum_{p\in\Omega}\big|\log ED(p)-\log D^*(p)\big|$$

```latex
\mathcal L_{\text{depth}}=\lambda(t)\cdot\frac{1}{|\Omega|}\sum_{p\in\Omega}\big|\log ED(p)-\log D^*(p)\big|
```

$$\Omega=\{p:\ p\in M_{\text{đường}},\ 0{,}5<D^*(p)\le 40\ \text{m}\}$$

```latex
\Omega=\{\,p:\ p\in M_{\text{road}},\ 0.5<D^*(p)\le 40\ \text{m}\,\}
```

$$\lambda(t)=0{,}1\cdot\min\!\Big(1,\ \max\!\big(0,\ \tfrac{t-1000}{1000}\big)\Big)$$

```latex
\lambda(t)=0.1\cdot\min\!\Big(1,\max\!\big(0,\tfrac{t-1000}{1000}\big)\Big)
```

**Chữ trên slide:**
* **Pixel được tính (Ω):** thuộc mặt nạ đường và có D\* trong khoảng 0,5–40 m.
* **Vì sao dùng log:** phạt sai số tương đối. Lệch 10% ở 5 m hay ở 30 m bị phạt như nhau. Ngưỡng |log ED − log D\*| = 0,14 tương ứng lệch 15%.
* **Khi nào bật:** từ bước 1.000, trọng số tăng dần tới 0,1 ở bước 2.000 rồi giữ nguyên. Mô hình có thời gian dựng cảnh từ ảnh và lidar trước khi bị ép độ sâu.
* **Vì sao loss sửa được lỗi rò:** đạo hàm của ED theo trọng số wᵢ tỉ lệ với (zᵢ − ED). Khi ED quá xa, loss giảm trọng số của Gaussian nằm sau và tăng trọng số của Gaussian mặt đường, buộc lớp mặt đường đặc lại.

```latex
\frac{\partial ED}{\partial w_i}=\frac{z_i-ED}{\sum_j w_j}
```

**Hình:** `dl_inputs.png`
**Chú thích:** *Trái: pixel được tính loss (mặt nạ đường). Phải: D\* đích của chính các pixel đó.*

---

## Slide 3. Loss được tính thế nào trong mỗi bước train

**Tiêu đề:** Gắn loss độ sâu vào quá trình train SplatAD

**Sơ đồ (5 khối, nối bằng mũi tên):**

```
Ảnh train i ─► Render ED ─┐
                          ├─► Chọn pixel Ω ─► |log ED − log D*| ─► Cộng vào tổng loss
Mặt nạ + D* của ảnh i ────┘
```

**Chữ trên slide:**
1. **Chuẩn bị trước (1 lần cho mỗi ảnh train):** tính D\* ở độ phân giải 1/4 (480 × 270) bằng cách cho tia camera cắt bản đồ độ cao, rồi lưu lại cùng mặt nạ đường.
2. **Render:** SplatAD render ảnh màu và độ sâu ED như bình thường.
3. **Ghép độ phân giải:** phóng D\* về độ phân giải render. Pixel chỉ được giữ khi cả 4 mẫu D\* xung quanh đều hợp lệ, để không trộn độ sâu qua mép mặt nạ.
4. **Tính loss** trên các pixel Ω. Ảnh có dưới 64 pixel hợp lệ thì bỏ qua.
5. **Cộng vào tổng loss**, không thay loss nào của SplatAD:

$$\mathcal L=\mathcal L_{\text{ảnh}}+\mathcal L_{\text{lidar}}+\mathcal L_{\text{SplatAD khác}}+\mathcal L_{\text{depth}}$$

```latex
\mathcal L=\mathcal L_{\text{image}}+\mathcal L_{\text{lidar}}+\mathcal L_{\text{SplatAD, other}}+\mathcal L_{\text{depth}}
```

**Đặc điểm cần nêu:**
* **Chỉ dùng dữ liệu train:** D\* được dựng từ lidar của frame train.
* **Chỉ tác động lúc train:** mô hình đầu ra vẫn là SplatAD, cách render không đổi.
* **Không sửa mã gốc:** loss được gắn thêm lúc chạy, không sửa mã nguồn SplatAD.

---

## Lời nói gợi ý (khoảng 1 phút 30 giây)

SplatAD tính độ sâu của một pixel bằng trung bình có trọng số độ sâu các Gaussian dọc tia camera. Nếu lớp Gaussian mặt đường bị rò, một phần trọng số lọt xuống các Gaussian nằm sau. Ví dụ chỉ 20% trọng số ở 60 m đã kéo độ sâu từ 5 m lên 16 m. Loss ảnh không thấy được lỗi này, còn lidar thì quá thưa. Vì vậy em giám sát độ sâu ngay trên tia camera.

Em so độ sâu render với D\* trên các pixel mặt đường trong tầm 40 m, dùng hiệu log để phạt sai số tương đối, nên gần hay xa đều được coi như nhau. Loss bật từ bước 1.000 và tăng dần tới trọng số 0,1. Khi độ sâu render quá xa, loss sẽ giảm trọng số của các Gaussian nằm sau và tăng trọng số của lớp mặt đường.

Về cài đặt, D\* của mỗi ảnh train chỉ tính một lần rồi lưu lại. Ở mỗi bước, em phóng D\* về độ phân giải render, chọn pixel hợp lệ, tính loss và cộng vào tổng loss của SplatAD. Loss chỉ có tác dụng lúc train, mô hình đầu ra và cách render vẫn giữ nguyên.
