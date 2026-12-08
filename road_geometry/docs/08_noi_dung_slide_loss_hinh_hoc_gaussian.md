# Nội dung slide: loss giám sát hình học Gaussian (mục Phương pháp đề xuất)

Chỉ trình bày phương pháp, chưa đưa kết quả. Cấu hình theo `r1`: loss dẹt và loss pháp tuyến, mỗi loss λ = 0,1. Model chốt cuối `r13` (06/12/2026) giữ nguyên hai loss này và thêm loss độ rộng, camera ảo (trình bày ở docs/09, docs/03 mục 3.4). Mã: `road_geometry/splatad_tools/splatad_e2.py` (`RoadPrior.select`, `e3_terms`, `E2.e3_loss`).
Hình: `presentation/figs/gl_select.png`, `presentation/figs/gl_flat_normal.png` (dựng bằng `presentation/make_geomloss_figs.py`, mặt cắt 2D minh hoạ).

---

## Slide 1. Vì sao cần ràng buộc hình học

**Tiêu đề:** Độ sâu đúng chưa đủ: mặt đường còn phải phẳng

* Loss độ sâu chỉ ràng buộc **độ sâu trung bình** dọc tia. Nhiều cách sắp xếp Gaussian cho cùng một độ sâu: Gaussian dày, nghiêng lung tung hay dẹt nằm sát mặt đường đều được.
* Mặt đường thật là một lớp **mỏng và phẳng**. Nếu Gaussian dày hoặc nghiêng, bề mặt render bị gồ ghề, và hình dạng mặt đường có thể sai khi nhìn từ góc khác, ví dụ khi xe dịch sang làn bên.
* Ý tưởng: ràng buộc **trực tiếp hình dạng của từng Gaussian mặt đường**: phải dẹt, và mặt phẳng của nó phải nằm theo hướng mặt đường lấy từ bản đồ độ cao.
* Ý tưởng dùng trục ngắn nhất của Gaussian làm pháp tuyến theo hướng các phương pháp dựng bề mặt bằng Gaussian như PGSR.

**Hình:** `gl_flat_normal.png`
**Chú thích:** *Mặt cắt minh hoạ. Trái: Gaussian dày và nghiêng, pháp tuyến n_G lệch khỏi pháp tuyến mặt đường. Phải: mục tiêu, Gaussian dẹt và nằm theo mặt đường.*

---

## Slide 2. Chọn Gaussian nào để ràng buộc

**Tiêu đề:** Chỉ ràng buộc lớp Gaussian mặt đường

Một Gaussian được chọn khi **đủ cả ba** điều kiện:
1. **Tĩnh:** không thuộc xe hay người đang chuyển động (SplatAD tách sẵn Gaussian tĩnh và động).
2. **Nằm trên ô đường:** vị trí (x, y) rơi vào ô được bỏ phiếu là mặt đường.
3. **Sát mặt đất:** tâm cách mặt đất không quá 0,3 m.

$$\mathcal G=\{\,G\ \text{tĩnh}:\ (x_G,y_G)\in\text{ô đường},\ |z_G-h(x_G,y_G)|\le 0{,}3\ \text{m}\,\}$$

```latex
\mathcal G=\{\,G\ \text{static}:\ (x_G,y_G)\in\text{road cells},\ |z_G-h(x_G,y_G)|\le 0.3\ \text{m}\,\}
```

* Tập 𝒢 được chọn lại ở **mỗi bước** train, vì Gaussian di chuyển, sinh thêm hoặc bị xoá trong quá trình train.
* Xe, cây, vỉa hè **không bị ép phẳng**, vì hình dạng thật của chúng không phẳng.
* h là độ cao từ bản đồ, đã cộng bù 1,2 cm cho khớp với lidar mặt đường.

**Hình:** `gl_select.png`
**Chú thích:** *Xanh: Gaussian mặt đường được ràng buộc. Cam (xe), xám (vỉa hè, cây): không bị ràng buộc.*

---

## Slide 3. Hai loss hình học

**Tiêu đề:** Loss dẹt và loss pháp tuyến

Mỗi Gaussian có ba trục với độ dài s₁, s₂, s₃. **Trục ngắn nhất** là độ dày, và hướng của nó được coi là **pháp tuyến n_G** của Gaussian.

**1. Loss dẹt:** ép độ dày xuống dưới 3 mm.

$$\mathcal L_{\text{dẹt}}=\frac{1}{|\mathcal G|}\sum_{G\in\mathcal G}\max\!\big(0,\ \log s_{\min}(G)-\log 3\ \text{mm}\big)$$

```latex
\mathcal L_{\text{flat}}=\frac{1}{|\mathcal G|}\sum_{G\in\mathcal G}\max\!\big(0,\ \log s_{\min}(G)-\log 3\,\text{mm}\big)
```

* Gaussian đã mỏng hơn 3 mm thì **không bị phạt thêm**. Không ép về 0, vì quá mỏng dễ gây lỗi số và lọt tia.
* Dùng log vì SplatAD lưu kích thước dưới dạng log, và để phạt theo **tỉ lệ**: dày gấp đôi bị phạt như nhau dù to hay nhỏ.
* Chỉ phạt trục ngắn nhất, hai trục còn lại tự do, nên Gaussian vẫn trải rộng được trên mặt đường.

**2. Loss pháp tuyến:** xoay Gaussian cho mặt phẳng của nó nằm theo mặt đường.

$$\mathcal L_{\text{pháp tuyến}}=\frac{1}{|\mathcal G|}\sum_{G\in\mathcal G}\Big(1-\big|\mathbf n_G\cdot\mathbf n_{\text{đường}}(x_G,y_G)\big|\Big)$$

```latex
\mathcal L_{\text{normal}}=\frac{1}{|\mathcal G|}\sum_{G\in\mathcal G}\Big(1-\big|\mathbf n_G\cdot\mathbf n_{\text{road}}(x_G,y_G)\big|\Big)
```

* n_đường lấy từ độ dốc bản đồ độ cao tại vị trí của Gaussian.
* Tích vô hướng bằng cos của góc lệch: trùng hướng thì loss = 0, vuông góc thì loss = 1.
* Lấy **trị tuyệt đối** vì trục của Gaussian không có chiều: hướng lên hay hướng xuống đều là cùng một mặt phẳng.
* n_đường được giữ cố định (không có đạo hàm), nên loss chỉ **xoay** Gaussian, không dịch chuyển nó.

**Tổng loss:**

$$\mathcal L=\mathcal L_{\text{SplatAD}}+\mathcal L_{\text{depth}}+\lambda(t)\,\big(\mathcal L_{\text{dẹt}}+\mathcal L_{\text{pháp tuyến}}\big),\qquad \lambda=0{,}1$$

```latex
\mathcal L=\mathcal L_{\text{SplatAD}}+\mathcal L_{\text{depth}}+\lambda(t)\big(\mathcal L_{\text{flat}}+\mathcal L_{\text{normal}}\big),\quad \lambda_{\max}=0.1
```

λ(t) dùng chung lịch với loss độ sâu: bật từ bước 1.000, tăng dần tới 0,1 ở bước 2.000.

---

## Giải thích thêm (nếu bị hỏi)

* **Vì sao hai loss chứ không một?** Loss dẹt chỉ làm Gaussian mỏng, không quan tâm nó nằm nghiêng hay đứng. Loss pháp tuyến chỉ quan tâm hướng của trục ngắn nhất, mà trục này chỉ có ý nghĩa khi Gaussian đủ dẹt. Hai loss bổ sung cho nhau.
* **Vì sao không ép tâm Gaussian nằm đúng trên mặt đất?** Việc giữ đúng khoảng cách đã do loss độ sâu đảm nhận. Ràng buộc vị trí thêm (loss "neo") và điểm khởi tạo giả trên mặt đường đã được thử nhưng không giữ lại trong model chốt.
* **Pháp tuyến mặt đường lấy ở đâu?** Từ độ dốc của bản đồ độ cao: n = (−∂h/∂x, −∂h/∂y, 1) rồi chuẩn hoá, tính trên bản đồ đã làm mượt thêm một lần.
* **Có ảnh hưởng tốc độ render không?** Không. Loss chỉ tác động lúc train; mô hình đầu ra vẫn là SplatAD.

---

## Lời nói gợi ý (khoảng 1 phút 30 giây)

Loss độ sâu chỉ kéo độ sâu trung bình dọc tia về đúng chỗ. Nhưng cùng một độ sâu có thể được tạo bởi nhiều cách sắp xếp Gaussian: dày, nghiêng hoặc dẹt. Mặt đường thật là một lớp mỏng và phẳng, nên em thêm ràng buộc lên chính hình dạng của Gaussian mặt đường.

Trước hết em chọn Gaussian nào để ràng buộc: Gaussian tĩnh, nằm trên ô đường, và tâm cách mặt đất không quá 30 cm. Xe, cây và vỉa hè không bị ép phẳng.

Với mỗi Gaussian được chọn, trục ngắn nhất là độ dày và cũng là pháp tuyến. Loss dẹt ép độ dày xuống dưới 3 mm. Loss pháp tuyến xoay Gaussian sao cho pháp tuyến của nó trùng với pháp tuyến mặt đường lấy từ bản đồ độ cao. Hai loss có trọng số 0,1 và bật cùng lúc với loss độ sâu. Kết quả mong muốn là mặt đường trở thành một lớp mỏng, nằm đúng hướng, nhìn từ góc nào cũng phẳng.
