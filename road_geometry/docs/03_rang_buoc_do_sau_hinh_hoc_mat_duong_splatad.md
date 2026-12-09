# Ràng buộc độ sâu và hình học mặt đường cho SplatAD

*Báo cáo kỹ thuật. Dữ liệu: PandaSet. Điều kiện huấn luyện như bài báo SplatAD (30 001 bước, tối đa 5 triệu Gaussian).*

---

## Tóm tắt

SplatAD [1] render ảnh camera rất giống ảnh thật, nhưng **độ sâu** mà nó render cho mặt đường gần xe lại sai nặng. Trên các frame đánh giá, 45–77% pixel đường trong phạm vi 0–10 m lệch hơn 15% so với độ sâu thật, phần lớn là báo xa gấp nhiều lần. Phân tích cho thấy nguyên nhân là **lớp mặt đường bị rò**: tia camera đi xuyên qua mặt đường, và màu đường được lấy từ các Gaussian nằm dưới mặt đất hoặc ở rất xa. Các chỉ số ảnh (PSNR, SSIM, LPIPS) không phát hiện được lỗi này.

Chúng tôi đề xuất một bộ ràng buộc cho mặt đường, gắn vào SplatAD mà không đổi kiến trúc, cách render hay định dạng checkpoint. Bộ ràng buộc gồm năm thành phần:
1. giám sát độ sâu dày cho mọi pixel đường của camera, với độ sâu tham chiếu D\* lấy từ bản đồ độ cao dựng bằng lidar, phủ cả vùng mù lidar;
2. loại các điểm khởi tạo ngẫu nhiên nằm dưới mặt đất;
3. loss dẹt và loss pháp tuyến cho Gaussian mặt đường, theo pháp tuyến cục bộ của bản đồ độ cao;
4. loss giới hạn độ rộng của Gaussian mặt đường và của các Gaussian nằm dưới mặt đường;
5. giám sát độ sâu một phía ở camera ảo dịch ngang, tức ở góc nhìn không có ảnh thật.

| Chỉ số (frame đánh giá) | SplatAD | Đề xuất |
|---|---|---|
| Pixel đường sai độ sâu >15%, 0–10 m, tư thế camera thật (trung bình front, left, right) | 60,7% | **0,1%** |
| Pixel đường sai độ sâu >15%, 54 góc nhìn dịch làn từ 0 đến ±3 m, trung bình / trung vị | 65,4% / 70,7% | **13,8% / 1,1%** |
| Điểm lidar thật trên mặt đường, 1–10 m, sai >15% | 64,4% | **0,1%** |
| Phần trọng số của tia nằm sau mặt đường, 1–10 m | 18,4% | **0,8%** |
| Lệch pháp tuyến bề mặt render, trung vị | 61,6° | **4,7°** |
| Độ cao bề mặt render lệch mặt đất thật, p90, dịch làn 3 m | 661 cm | **14,7 cm** |
| PSNR / PSNR vùng đường (dB) | **24,22** / 28,33 | 24,20 / **28,45** |
| LPIPS | **0,2615** | 0,2767 |
| FID dịch làn 2 m / 3 m | **82,6** / 100,9 | 83,0 / **99,1** |

Kết quả độ sâu được kiểm chứng bằng điểm lidar thật, kể cả lidar PandarGT không dùng khi huấn luyện. Ablation cho thấy:
- **Giám sát độ sâu là thành phần quyết định.** Chỉ dùng ràng buộc hình học mà không giám sát độ sâu thì kết quả còn tệ hơn SplatAD gốc (91–96% pixel sai).
- **Lỗi dịch làn của bộ ràng buộc chỉ gồm thành phần 1–3 là lỗi báo gần**, do Gaussian mặt đường quá rộng. Lỗi này cần đủ cả thành phần 4 lẫn 5 mới sửa được ở phần lớn góc nhìn (từ frame 4 trở đi).

Cái giá phải trả là LPIPS tăng 0,0152, vượt ngưỡng 0,01 đặt trước khi chạy, vì mặt đường render ra mịn hơn ảnh thật. Mọi kết quả thuộc **một scene, một seed**. Các số liệu chính của SplatAD (`base`), D+G (`r1`) và Đề xuất (`r13`) thuộc bộ chạy thống nhất trên mã nguồn hiện tại (`server_results/paper_084_r13/`, `server_results/lanecheck/`); các bảng ablation mở rộng (19 cấu hình) giữ từ commit `a9781a2`.

---

## 1. Giới thiệu

Mô phỏng cảm biến cho xe tự lái cần cả **ảnh** lẫn **hình học** đúng: để render từ góc nhìn mới (đổi làn, đổi độ cao camera), giả lập lidar, hay dùng độ sâu cho các tác vụ phía sau. SplatAD [1] là phương pháp 3D Gaussian Splatting đầu tiên render được cả camera lẫn lidar cho cảnh lái xe động, và đạt chất lượng ảnh cao trên PandaSet.

Bản đồ độ sâu mà SplatAD render cho scene 084 có những **mảng sáng** trên mặt đường gần xe: độ sâu 100–200 m ở chỗ thực tế chỉ cách 3–8 m. Lỗi này không thấy trên ảnh RGB, nên các chỉ số ảnh không phát hiện được.

Đóng góp của báo cáo:
1. **Phân tích định lượng** nguyên nhân lỗi độ sâu mặt đường của SplatAD. Ground truth độ sâu được dựng độc lập từ lidar của các frame đánh giá (mục 3).
2. **Bộ ràng buộc mặt đường** gồm năm thành phần, gắn vào SplatAD bằng cách vá model ngay trong tiến trình huấn luyện (mục 4).
3. **Đánh giá trong cùng điều kiện huấn luyện với bài báo SplatAD**, đo trực tiếp hình học mặt đường, ở cả tư thế camera thật lẫn khi dịch làn, và kiểm chứng bằng điểm lidar thật (mục 6).
4. **Ablation và phân tích thiết kế**, gồm cả các phương án đã thử rồi loại: miễn phạt độ đục cho mặt đường, điểm khởi tạo giả kèm neo mềm, và phạt Gaussian sâu dưới mặt đường (mục 7).

---

## 2. Công trình liên quan

**Ràng buộc hình học cho Gaussian mặt đường.** Trong tái dựng cảnh lái xe bằng Gaussian Splatting, mặt đường là vùng dễ sai hình học nhất. Nhựa đường ít vân, và camera chủ yếu nhìn dọc theo hướng xe chạy, nên loss ảnh không đủ để xác định vị trí các Gaussian trên đường.
- AutoSplat [3] xác định Gaussian mặt đường bằng cách chiếu điểm lidar lên mặt nạ phân đoạn, rồi phạt góc roll, góc pitch và độ dày theo phương thẳng đứng của chúng. Ràng buộc này làm giảm FID ở góc nhìn dịch làn từ 4,8 điểm (dịch 1 m) đến 18,9 điểm (dịch 3 m).
- HUGSIM [4] biểu diễn mặt đất bằng nhiều mặt phẳng cục bộ, cố định hướng xoay và độ dày của Gaussian mặt đất. Ablation của HUGSIM cho thấy khi bỏ ràng buộc này, chỉ số ảnh ở góc nhìn nội suy còn tốt hơn, trong khi ảnh ở góc nhìn ngoại suy có nhiều lỗi. Tức là chỉ số ảnh thông thường không phản ánh sai số hình học của mặt đất.
- D²GS [5] kéo Gaussian mặt đường về độ cao trung bình của mặt đường, đồng thời buộc chúng dẹt và có pháp tuyến thẳng đứng.
- Ba phương pháp trên giả định cả mặt đường có chung một pháp tuyến. DHGS [6] dùng một trường khoảng cách có dấu (SDF) học từ lidar mặt đường để kéo tâm và căn pháp tuyến Gaussian, đổi lại phải tách cảnh thành hai mô hình Gaussian riêng.
- ExtraGS [8] đặt cố định Gaussian đường lên một bản đồ độ cao do MLP học từ ảnh, và bổ sung ảnh giả từ mô hình khuếch tán cho góc nhìn dịch làn. Bề mặt đường không dùng lidar hay độ sâu nào, và chỉ được đánh giá bằng chỉ số ảnh.

Điểm chung của nhóm này là chỉ ràng buộc vị trí và hình dạng của **từng Gaussian**. Chúng không kiểm tra trực tiếp độ sâu render dọc theo tia camera, trong khi chính đại lượng này quyết định ảnh ở góc nhìn mới.

**Giám sát độ sâu dày.** Lidar chỉ cho độ sâu thưa và gần như không phủ phần mặt đường sát xe.
- TCLC-GS [7] gộp các lần quét lidar, học một SDF trên octree, trích mesh rồi ray-trace để có bản đồ độ sâu dày cho mọi ảnh huấn luyện. Trên Waymo, AbsRel giảm từ 0,42 (3DGS) xuống 0,03.
- D²GS [5] khởi tạo độ sâu từ một mô hình ước lượng đa view, rồi tinh chỉnh dần bằng mô hình khuếch tán trong lúc huấn luyện.

Cả hai giám sát trên toàn ảnh và báo cáo sai số trung bình so với lidar thưa, nên chưa cho biết độ chính xác riêng của mặt đường gần xe.

**Định vị nghiên cứu.** Chúng tôi kết hợp hai hướng trên trong SplatAD, chỉ cho mặt đường, và giữ nguyên kiến trúc lẫn cách render của mô hình gốc:
- Độ sâu tham chiếu dày cho pixel đường được tính bằng cách cắt tia camera với bản đồ độ cao dựng từ lidar, không cần dựng mesh. Bản đồ này dùng để giám sát độ sâu render chứ không chỉ để đặt vị trí Gaussian.
- Loss dẹt và pháp tuyến dùng pháp tuyến cục bộ từ độ dốc bản đồ độ cao, nên mặt đường theo được độ dốc thật mà không phải tách cảnh hay khoá cứng Gaussian lên một bề mặt cố định.
- Chúng tôi loại các điểm khởi tạo ngẫu nhiên dưới mặt đất, một nguyên nhân gây rò đặc thù của SplatAD.
- Để giữ độ sâu đúng khi dịch làn, chúng tôi giới hạn độ rộng Gaussian mặt đường và giám sát độ sâu ở camera ảo. Camera ảo chỉ cần bản đồ độ cao, không cần ảnh giả.

Cuối cùng, chúng tôi đánh giá trực tiếp hình học mặt đường thay vì chỉ dựa vào chỉ số ảnh: tỉ lệ pixel sai độ sâu theo khoảng cách và theo mức dịch làn, độ gồ ghề và độ lệch pháp tuyến của bề mặt render.

---

## 3. Phân tích lỗi độ sâu mặt đường của SplatAD

SplatAD biểu diễn cảnh bằng hàng triệu Gaussian 3D và học từ hai nguồn: **ảnh camera** (loss L1 + SSIM) và **lidar** (loss độ sâu dọc tia lidar). Độ sâu camera được render bằng *độ sâu kỳ vọng* ED = Σwᵢzᵢ / Σwᵢ, với wᵢ là trọng số đóng góp của Gaussian i lên pixel và zᵢ là độ sâu tâm của nó.

**Bảng 1.** Chẩn đoán SplatAD gốc, front_camera, mặt đường 0–10 m, frame đánh giá.

| Quan sát | Giá trị | Ý nghĩa |
|---|---|---|
| Pixel đường có ED sai >15% | 40,5% | Lỗi phổ biến |
| Pixel đường có ED ≥ 1,5 × độ sâu thật ("mảng sáng") | 26,5% | Phần lớn lỗi là **báo xa** |
| Độ đục tích luỹ < 0,5 ("thủng") | 0% | Ảnh vẫn đục hoàn toàn |
| Tắt Gaussian dưới mặt đất | pixel sai 40,5% → 82,2% | Trọng số dồn sang Gaussian **còn xa hơn**: mặt đường bị rò |

Chúng tôi xác định bốn nguyên nhân:
- **(a) Không có giám sát độ sâu trên tia camera.** Loss lidar chỉ tác động dọc tia lidar. Vùng sát xe, nơi lidar không quét tới, và khoảng trống giữa các vòng quét hoàn toàn không bị ràng buộc.
- **(b) Mơ hồ hình học.** Nhựa đường đều màu và xe chạy thẳng, nên loss ảnh không phân biệt được màu đến từ Gaussian trên mặt đường hay từ Gaussian xa hơn trên cùng tia.
- **(c) Khởi tạo đưa Gaussian xuống dưới đất.** Mã gốc thêm 300 nghìn điểm ngẫu nhiên trong hộp cảnh (z từ −25 đến 25 m), khoảng một nửa nằm dưới mặt đất. Lidar không phạt chúng vì chúng nằm *sau* bề mặt.
- **(d) Regularizer độ đục của MCMC** đẩy độ đục xuống ở mọi nơi, kể cả mặt đường.

---

## 4. Phương pháp

Mọi thành phần được cài trong [`splatad_tools/splatad_e2.py`](../splatad_tools/splatad_e2.py). Script vá lớp `SplatADModel` / `SplatADPipeline` ngay trong tiến trình, rồi gọi đúng lệnh huấn luyện gốc của neurad-studio. Mỗi thành phần bật hoặc tắt được riêng, và checkpoint có định dạng giống hệt SplatAD gốc.

### 4.1 Bản đồ độ cao, mask đường và ô đường

- **Bản đồ độ cao h(x, y)**, ô 0,5 m, dựng bằng cách gộp điểm lidar của các **frame huấn luyện** và lấy phân vị 10% trong mỗi ô. Scene 084 có 3,34 triệu điểm và 65 462 ô sau khi lọc. Mặt đường **không** phẳng: xấp xỉ cả đường bằng một mặt phẳng thì sai trung vị 10 cm, p90 24 cm. Pháp tuyến cục bộ n_road(x, y) tính từ độ dốc của bản đồ.
- **Mask đường** do SegFormer [11] (huấn luyện trên Cityscapes) tạo cho mọi ảnh camera ([`road_masks.py`](../splatad_tools/road_masks.py)), giữ các pixel có độ tin cậy ≥ 0,7.
- **Ô đường.** Mỗi tia qua pixel của mask đường bỏ phiếu cho ô bản đồ mà nó cắt. Một ô là ô đường khi có ít nhất 3 phiếu và ít nhất 60% số phiếu là đường. Scene 084 có 23 610 ô đường (5 902 m²); 97,1% trong số đó có điểm lidar.
- **Gaussian mặt đường** là Gaussian tĩnh nằm trên ô đường, có tâm cách mặt đất không quá 0,3 m.

![Segment map](figs/hinh1_segment_map.jpg)
*Hình 1. Ảnh gốc | segment map SegFormer | mask đường được dùng (front_camera, frame 40).*

### 4.2 Giám sát độ sâu mặt đường (D)

Độ sâu tham chiếu D\* của mỗi pixel đường là khoảng cách tới điểm mà tia camera cắt bản đồ độ cao. D\* có giá trị **cả trong vùng mù lidar**, vì bản đồ được gộp từ nhiều frame. Loss:

  𝓛_D = mean_{pixel đường} | log ED − log D\* |

với D\* trong khoảng 0,5–40 m, tính trên ảnh giảm 1/4 độ phân giải. Đạo hàm của ED theo trọng số của Gaussian i tỉ lệ với (zᵢ − ED), nên loss này **phạt trực tiếp phần trọng số nằm sau mặt đường**, tức chính thứ tạo ra mảng sáng.

### 4.3 Loại khởi tạo dưới mặt đất (I)

Loại các điểm khởi tạo ngẫu nhiên (`close_points`) nằm dưới mặt đất quá 0,5 m. Scene 084 bỏ 139 060 điểm.

### 4.4 Loss hình học: dẹt và pháp tuyến (G)

Áp cho Gaussian mặt đường. Pháp tuyến nᵢ của Gaussian là trục ngắn nhất của nó, như PGSR [10].

  𝓛_flat = mean ReLU(log s_min − log 3 mm),  𝓛_normal = mean (1 − |nᵢ · n_road(xᵢ)|)

𝓛_flat giữ trục mỏng nhất ≤ 3 mm mà không ép về 0. 𝓛_normal đặt mặt Gaussian song song với mặt đường cục bộ.

### 4.5 Loss độ rộng (W)

Gaussian mặt đường rộng làm độ sâu báo gần khi nhìn xiên, vì ED lấy theo tâm Gaussian (phân tích ở mục 7.6). Loss độ rộng giới hạn **hai trục lớn**:

  𝓛_W = mean ReLU(log s − log 10 cm),  s ∈ {hai trục lớn}

Loss áp cho mọi Gaussian trên ô đường có tâm thấp hơn mặt đất +0,3 m, tức **cả dải mặt đường lẫn phần dưới mặt đường**. Nếu chỉ áp trong dải ±0,3 m (ký hiệu W₀), Gaussian rộng dồn xuống dưới dải, ra ngoài tầm của loss (mục 7.6).

### 4.6 Giám sát độ sâu ở camera ảo (V)

Mỗi bước, camera huấn luyện vừa dùng được dịch ngang ±U(0,5; 2) m, rồi render độ sâu của phần tĩnh ở 1/4 độ phân giải. D\* ở camera ảo tính như mục 4.2, trên các pixel có tia cắt ô đường với D\* ≤ 30 m:

  𝓛_V = mean ReLU(log ED − log 1,05·D\*)

Loss chỉ phạt **một phía** (báo xa), vì ở góc nhìn ảo không có ảnh thật để giữ màu. Camera ảo chỉ cần bản đồ độ cao và ô đường.

### 4.7 Hàm loss tổng

  𝓛 = 𝓛_SplatAD + λ (𝓛_D + 𝓛_flat + 𝓛_normal + 𝓛_W + 𝓛_V),  λ = 0,1

𝓛_SplatAD giữ nguyên, gồm cả regularizer độ đục của MCMC. Mọi loss thêm vào bật từ bước 1000 và tăng tuyến tính tới đủ λ ở bước 2000.

---

## 5. Thiết lập thí nghiệm

### 5.1 Dữ liệu và cách chia

- **PandaSet scene 084**: khoảng 8 giây, 6 camera và lidar 360°, đường phố nhiều làn, có dải phân cách.
- **Chia train/eval như SplatAD và NeuRAD [2]:** với mỗi cảm biến, một nửa số frame rải đều theo thời gian dùng để huấn luyện, nửa còn lại để đánh giá. Mọi số liệu là **tổng hợp góc nhìn mới** trên frame đánh giá mà model chưa thấy.
- **Ground truth độ sâu khi đánh giá** dựng bằng cùng phương pháp ở mục 4.2, nhưng **chỉ từ lidar của frame đánh giá**, nên độc lập với dữ liệu huấn luyện. So với điểm lidar thật trên pixel đường, ground truth này sai tương đối trung vị 0,3–1,4% tuỳ camera và khoảng cách.

### 5.2 Điều kiện huấn luyện

**Bảng 2.** Giống bài báo SplatAD.

| Thiết lập | Giá trị |
|---|---|
| Số bước | 30 001 |
| Densification | MCMC, tối đa 5 000 000 Gaussian (mọi model đều chạm trần) |
| Độ phân giải, learning rate, quỹ đạo actor | Mặc định của mã gốc (tăng độ phân giải dần, warm-up 2 500 bước) |
| Camera, actor | 6 camera; người đi bộ không mô hình như actor (mặc định của mã gốc) |
| Mã nguồn | neurad-studio `0d14d8e`, splatad `6e31ad7` |
| Phần cứng | RTX 6000 Ada 48 GB, mỗi model 1 GPU |

### 5.3 Ký hiệu cấu hình

Mỗi cấu hình được gọi theo các thành phần nó bật. Phương pháp đề xuất là **D+G+W+V** (cùng I). Mọi cấu hình, trừ SplatAD và SplatAD+M, đều gồm I; để gọn, ký hiệu không ghi I.

**Bảng 3.** Ký hiệu thành phần.

| Ký hiệu | Thành phần | Trong phương pháp đề xuất |
|---|---|---|
| D | Giám sát độ sâu mặt đường (mục 4.2) | ✓ |
| I | Loại khởi tạo dưới mặt đất (mục 4.3) | ✓ |
| G | Loss dẹt + pháp tuyến (mục 4.4) | ✓ |
| W | Loss độ rộng cho dải mặt đường và phần dưới mặt đường (mục 4.5); **W₀**: chỉ dải ±0,3 m | ✓ (W) |
| V | Camera ảo (mục 4.6) | ✓ |
| O | Miễn regularizer độ đục cho mọi Gaussian có tâm cách mặt đất ≤ 0,3 m; **O′**: chỉ trên ô đường | |
| P | Điểm khởi tạo giả + neo mềm: ô đường chưa có điểm lidar được rải 4 điểm trên mặt đất, màu lấy từ ảnh (2 694 điểm ở 675 ô); neo mean Huber((zᵢ − h(xᵢ, yᵢ))·n_z / δ), δ = 3 cm. **N**: chỉ neo | |
| S | Phạt độ đục của Gaussian trên ô đường có tâm sâu hơn 5 cm dưới mặt đất; **S′**: cả ô không phải đường | |
| M | MCMC dời/thêm Gaussian tới bước 25 000 (gốc: 15 000) | |

Các cấu hình được chạy theo bốn nhóm:

| Nhóm | Mục đích | Cấu hình |
|---|---|---|
| 1 | Thiết kế ban đầu: giám sát độ sâu, prior hình học | SplatAD; D+O; D+G+O; D+G+O+P; G+O+P (không D) |
| 2 | Phạm vi miễn phạt độ đục | D+G; D+G+O′; D+O′; D+G+O′+M; SplatAD+M |
| 3 | Điểm giả + neo khi không miễn phạt | D+G+P |
| 4 | Độ sâu khi dịch làn | D+G+V; D+G+W₀; D+G+W₀+N; D+G+W₀+V; D+G+W+S; D+G+W+S+O′; D+G+W+S′; D+G+W+S+V; **D+G+W+V (đề xuất)** |

Tiêu chí dừng của nhóm 1–2 được đặt trước khi chạy (mục 5.5). Nhóm 3 và 4 chạy **sau khi đã biết kết quả** nhóm 1–2, nên là thăm dò; mục tiêu dịch làn của nhóm 4 được đặt ra sau nhóm 2.

> [!NOTE]
> **Bộ chạy thống nhất:** Mã nguồn hiện tại giữ 3 cấu hình cốt lõi (`base`, `r1`, `r13`) với cấu hình mặc định thống nhất (`--e2-dstar-pose viewmat --e2-dstar-offset True --vc-seed 0`). Toàn bộ số liệu so sánh chính giữa **SplatAD (`base`)**, **D+G (`r1`)** và **Đề xuất (`r13`)** ở Tóm tắt, Mục 6 và Kết luận lấy từ bộ chạy này (`server_results/paper_084_r13/`, `server_results/lanecheck/`). Các bảng ablation mở rộng ở Mục 7 (gồm các thành phần đã loại `O, O′, P, N, S, S′, M, W₀`) giữ từ commit `a9781a2`.

### 5.4 Chỉ số đánh giá

- **Độ sâu mặt đường**, trên front, left, right camera, theo khoảng cách 0–5, 5–10, 10–20, 20–40 m:
  - *pixel sai >15%*: \|ED − D\*\| / D\* > 0,15;
  - *mảng sáng*: ED ≥ 1,5·D\*.
- **Độ sâu khi dịch làn**, trên right_camera và left_camera, 40 frame đánh giá mỗi camera, dịch ngang −3, −2, 0, +2, +3 m. Một pixel là sai khi ED lệch D\* hơn 15%, hoặc khi tia không gặp bề mặt (độ đục tích luỹ < 0,5). Với scene 084, dịch dương là sang **trái**. "4 frame đầu" là frame đánh giá 0–3, đoạn đầu cảnh có ít ảnh huấn luyện nhất.
- **Hình học Gaussian:** số Gaussian dưới mặt đất, độ dày, độ lệch pháp tuyến, khoảng cách tới mặt đường, độ đục của lớp mặt đường.
- **Bề mặt render** ([`road_flatness.py`](../splatad_tools/road_flatness.py)), ở tư thế thật và khi dịch làn 1–3 m, chỉ tính Gaussian tĩnh:
  - độ cao lệch mặt đất thật (cm);
  - độ gồ ghề R: chênh độ cao giữa hai pixel kề nhau (cm);
  - lệch pháp tuyến (°);
  - tỉ lệ pixel sai độ sâu >15%.
- **Độ rò**, đo bằng hai cách:
  - phần trọng số của tia có tâm Gaussian xa hơn 1,15·D\*;
  - tỉ lệ pixel sai khi **tắt** các Gaussian nằm dưới mặt đất quá 0,5 m.
- **Kiểm chứng độc lập** ([`nvs_check.py`](../splatad_tools/nvs_check.py)): độ sâu render so với **từng điểm lidar thật**, không qua bản đồ độ cao; lidar do model render.
- **Chất lượng ảnh** trên mọi ảnh đánh giá của 6 camera:
  - PSNR, SSIM, LPIPS;
  - PSNR và dLPIPS tách vùng đường / ngoài đường. dLPIPS của một vùng là LPIPS của ảnh ghép: vùng đó lấy từ render, phần còn lại lấy từ ảnh thật.
- **Góc nhìn ngoại suy** (dịch làn 2–3 m, nâng camera 1 m, dịch hoặc xoay actor) không có ảnh thật, nên đo bằng **FID**.
- **So cặp theo ảnh:** hiệu chỉ số giữa hai model trên cùng ảnh. Khoảng tin cậy 95% tính bằng block bootstrap theo thời gian, khối 5 frame. Khoảng này chỉ phản ánh dao động giữa các frame, không gồm dao động do seed.

### 5.5 Tiêu chí đặt trước

Đặt trước khi chạy nhóm 1–2:
- **Độ sâu:** tỉ lệ pixel đường sai ở 0–10 m giảm ít nhất một nửa.
- **Ảnh:** PSNR (toàn bộ và front_camera) giảm không quá 0,3 dB; LPIPS tăng không quá 0,01; FID dịch làn 2–3 m không tăng.
- **Độ kín:** pixel sai khi tắt Gaussian dưới đất ≤ 30%, và trọng số sau mặt đường 1–10 m ≤ 3%.

---

## 6. Kết quả

### 6.1 So sánh tổng hợp

Bảng 4 so sánh SplatAD, phương pháp đề xuất, và cấu hình D+G (đề xuất bỏ W và V), là cấu hình tốt nhất trước khi xét dịch làn.

**Bảng 4.** Frame đánh giá (kết quả tái tạo trên mã nguồn hiện tại). **Đậm**: tốt nhất. Ba số cách nhau bằng dấu "/" là front / left / right.

| | SplatAD | D+G | **Đề xuất** |
|---|---|---|---|
| *Độ sâu mặt đường, tư thế thật* | | | |
| Pixel đường sai >15%, 0–10 m, front / left / right (%) | 40,5 / 77,4 / 64,1 | 0,0 / 0,1 / 0,2 | **0,0 / 0,1 / 0,1** |
| Pixel đường sai >15%, trung bình 3 camera, 0–10 / 10–20 / 20–40 m (%) | 60,7 / 53,3 / 38,0 | **0,1 / 2,9** / 2,9 | **0,1** / 3,0 / **2,8** |
| Trọng số sau mặt đường, 1–10 m (%) | 18,4 | 1,1 | **0,8** |
| Pixel sai khi tắt Gaussian dưới đất (%) | 82 / 93 / 89 | 18 / 9 / 14 | **13 / 2 / 14** |
| *Bề mặt render* | | | |
| Độ cao lệch mặt đất / lệch pháp tuyến, trung vị, tư thế thật | 32,6 cm / 61,6° | **1,6 cm** / 5,2° | 1,7 cm / **4,7°** |
| Độ gồ ghề R, trung vị, tư thế thật | 7,67 cm | **0,25 cm** | 0,29 cm |
| Dịch 3 m, 1–30 m: độ sâu sai >15% / độ cao lệch p90 / R | 64,1% / 661 cm / 11,3 cm | 6,2% / 18,8 cm / **0,32 cm** | **4,9% / 14,7 cm** / 0,40 cm |
| *Điểm lidar thật, sai >15%* | | | |
| Pandar64, mặt đường 1–10 m (%) | 64,4 | **0,1** | **0,1** |
| Pandar64, mặt đất ngoài đường 1–10 m (%) | 84,8 | 13,0 | **7,6** |
| PandarGT (không dùng khi huấn luyện), mặt đất ngoài đường 10–30 m (%) | 43,4 | **2,2** | 2,9 |
| *Lidar do model render* | | | |
| Sai số độ sâu kỳ vọng, trung vị (L2) | 0,0238 | 0,0178 | **0,0177** |
| Chamfer trung vị / độ chính xác ray drop | **2,41** / 0,9471 | 2,49 / **0,9482** | 2,70 / 0,9464 |
| *Ảnh* | | | |
| PSNR / PSNR vùng đường (dB) | **24,22** / 28,33 | 24,18 / **28,49** | 24,20 / 28,45 |
| LPIPS (thay đổi so với SplatAD) | **0,2615** | +0,0118 | +0,0152 |
| dLPIPS vùng đường / ngoài đường | **0,1052** / 0,1585 | 0,1187 / **0,1569** | 0,1203 / 0,1588 |
| FID dịch làn 2 m / 3 m | 82,6 / 100,9 | **78,0 / 95,1** | 83,0 / 99,1 |
| FID nâng camera 1 m | 100,1 | 97,7 | **97,0** |

- **Độ sâu ở tư thế thật:** cả D+G và đề xuất giảm pixel sai ở 0–10 m từ 40,5–77,4% xuống 0,0–0,2%. Đề xuất kín hơn D+G ở trọng số sau mặt đường (0,8% so với 1,1%) và ở phép tắt Gaussian dưới đất (front/left: 13/2% so với 18/9%).
- **Bề mặt render:** ở tư thế thật, đề xuất hơi gồ ghề hơn D+G (R 0,29 so với 0,25 cm) nhưng lệch pháp tuyến thấp hơn (4,7° so với 5,2°). Khi dịch 3 m, đề xuất bám mặt đất tốt hơn hẳn: độ cao lệch p90 14,7 so với 18,8 cm, và độ sâu sai 4,9 so với 6,2%.
- **Mặt đất ngoài đường cũng được sửa** (lidar thật: 84,8% → 7,6%), dù loss độ sâu chỉ áp cho pixel đường.
- **Ảnh:** PSNR ngang SplatAD (24,20 so với 24,22 dB), PSNR vùng đường cao hơn 0,12 dB. LPIPS **không đạt** ngưỡng đặt trước (+0,0152 so với ngưỡng 0,01); toàn bộ phần tăng nằm ở vùng đường (mục 7.4).

### 6.2 Độ sâu khi dịch làn

**Bảng 5.** Pixel đường sai >15% (%) theo camera và hướng dịch. Mỗi ô: 4 frame đầu / frame 4 trở đi. (\* `D+G+W+S+V` tham chiếu từ ablation mở rộng ở commit `a9781a2`.)

| Camera, dịch | SplatAD | D+G | **Đề xuất** | D+G+W+S+V\* |
|---|---|---|---|---|
| right, không dịch | 64,7 / 64,2 | 0,2 / 1,2 | **0,2 / 1,1** | 0,3 / 1,1 |
| right, dịch trái 3 m | 66,1 / 54,7 | 37,7 / 14,3 | 66,8 / **5,4** | 4,1 / 1,5 |
| right, dịch phải 3 m | 91,7 / 91,1 | **1,7 / 3,0** | **1,7 / 3,0** | 1,9 / 8,6 |
| left, không dịch | 76,7 / 75,0 | 1,9 / **0,3** | **0,5 / 0,3** | 0,4 / 0,3 |
| left, dịch trái 3 m | 88,9 / 93,6 | **3,0 / 1,3** | 7,4 / 2,2 | 1,9 / 2,5 |
| left, dịch phải 3 m | 81,3 / 56,6 | 35,4 / 5,0 | **15,1 / 1,9** | 2,0 / 1,0 |

**Bảng 6.** 54 góc nhìn: right_camera frame 0, 1, 10, 13, 17, 34 và left_camera frame 0, 5, 20, mỗi frame dịch −3, −2, 0, +2, +3 m; front_camera frame 0, 10, 20, mỗi frame dịch −3, 0, +3 m. Pixel đường sai >15% theo từng góc nhìn (%). (\* `D+G+W+S+V` từ commit `a9781a2`.)

| | SplatAD | D+G | **Đề xuất** | D+G+W+S+V\* |
|---|---|---|---|---|
| Trung bình | 65,4 | 14,1 | **13,8** | 8,3 |
| Trung vị | 70,7 | 2,4 | **1,1** | 0,9 |
| Góc tệ nhất | 93,9 | **93,9** | 100,0 | 99,9 |
| Số góc sai >15% | 54 | 12 | **11** | 5 |
| Số góc sai >50% | 43 | **8** | **8** | 3 |

**Bảng 7.** Pixel đường sai >15% khi dịch trái (%), đo bằng phép đo bề mặt render. Gộp 3 camera: tính theo pixel; right_camera: trung bình theo frame; front_camera và left_camera: theo camera ở mức dịch lớn nhất (từ `flatness.md`). (\* `D+G+O+P` và `D+G+P` từ commit `a9781a2`.)

| | Dịch (m) | D+G+O+P\* | D+G | D+G+P\* | **Đề xuất** |
|---|---|---|---|---|---|
| Gộp 3 camera | 1 | 2,0 | **1,6** | 2,5 | 4,6 |
| | 2 | 2,8 | **2,3** | 3,7 | 6,3 |
| | 3 | 4,4 | 6,2 | 6,9 | **4,9** |
| front_camera | 3 | 0,5 | **0,1** | 0,1 | 0,3 |
| left_camera | 3 | 3,4 | **1,9** | 2,8 | 3,2 |
| right_camera | 0 | 2,8 | 2,1 | 2,5 | **1,9** |
| | 1 | 4,5 | **4,2** | 6,6 | 13,2 |
| | 2 | 6,4 | **6,0** | 9,5 | 17,6 |
| | 3 | 9,1 | 16,7 | 17,6 | **11,2** |

- **SplatAD sai ở mọi góc nhìn, kể cả tư thế thật, và luôn báo xa** (trung vị từ +18% đến hơn +1000%). Ở các pixel sai, trọng số rơi vào Gaussian nằm sau điểm chạm đất hàng mét, sâu dưới mặt đất 1–25 m, trục lớn 1–15 m. Đây là lỗi rò ở mục 3, không phải lỗi riêng của dịch làn.
- **D+G sai nặng khi dịch về phía chưa thấy:** ở 4 frame đầu, right_camera dịch trái 3 m sai 37,7%, left_camera dịch phải 3 m sai 35,4%. Hai trường hợp đối xứng nhau; cơ chế ở mục 7.6.
- **Đề xuất giảm mạnh sai số từ frame 4 trở đi và ở dịch 3 m:** `right_camera` dịch trái 3 m (frame 4+) giảm từ 14,3% xuống **5,4%**, `left_camera` dịch phải 3 m giảm từ 5,0% xuống **1,9%** (frame 0–3: từ 35,4% xuống 15,1%), và trung vị trên 54 góc nhìn giảm từ 2,4% xuống **1,1%**.
- **Hạn chế còn lại ở đầu cảnh (frame 0–3):** trên `right_camera` frame 0 và frame 1 dịch trái 2 m vẫn còn sai nặng do lỗi báo gần (100,0% và 99,9%), kéo `right_camera` dịch trái 3 m ở 4 frame đầu lên 66,8% và tỉ lệ sai gộp ở dịch 1–2 m lên 4,6–6,3%. Như vậy camera ảo tập trong khoảng 0,5–2 m và chỉ phạt báo xa một phía vẫn chưa đủ ở đoạn ít ảnh huấn luyện này. Lý do không chọn `D+G+W+S+V` dù nó tốt hơn ở đầu cảnh: xem mục 7.7.

![Độ sâu khi dịch làn](figs/hinh2_dich_lan.jpg)
*Hình 2. `right_camera`, frame đánh giá 34, dịch trái 3 m. Hàng trên: ảnh thật chưa dịch. Các hàng dưới: `base` (SplatAD gốc), `r1` (D+G) và `r13` (Đề xuất); ba cột: ảnh render, độ sâu ED, sai số độ sâu mặt đường (đỏ: báo xa, xanh: báo gần, trắng: đúng). SplatAD sai 56,9% (chủ yếu báo xa do mặt đường rò), D+G sai 12,6% (chủ yếu báo gần do Gaussian mặt đường quá rộng, mục 7.6), còn phương pháp đề xuất giảm xuống 0,7%.*

### 6.3 Kiểm chứng bằng điểm lidar thật và lidar render

Ground truth ở các phép đo trên dựng từ bản đồ độ cao, cùng kiểu với tín hiệu giám sát. Để loại thiên vị đó, chúng tôi so độ sâu render trực tiếp với **từng điểm lidar**, không qua bản đồ: Pandar64 (lần quét đánh giá, 6 camera) và **PandarGT**, lidar hướng trước **không dùng khi huấn luyện ở bất kỳ model nào** (3 camera trước).

**Bảng 8.** Độ sâu render so với điểm lidar thật: tỉ lệ sai >15% (%).

| Lidar, vùng | Khoảng cách | Số điểm (nghìn) | SplatAD | D+O | D+G+O | D+G+O+P | D+G | D+G+O′ | D+O′ |
|---|---|---|---|---|---|---|---|---|---|
| Pandar64, đường | 1–10 m | 297 | 65,3 | 0,3 | 0,1 | 0,1 | **0,1** | 0,1 | 0,2 |
| | 10–30 m | 475 | 44,2 | **0,3** | **0,3** | 0,4 | 0,4 | **0,3** | **0,3** |
| | 30–60 m | 44 | 16,7 | 0,6 | 0,6 | **0,6** | 0,9 | 0,6 | 0,6 |
| PandarGT, đường | 1–10 m | 572 | 34,8 | 0,0 | 0,0 | 0,1 | **0,0** | 0,0 | 0,1 |
| | 10–30 m | 915 | 30,0 | 0,0 | 0,0 | 0,0 | **0,0** | 0,0 | 0,0 |
| | 30–60 m | 64 | 16,1 | 0,2 | 0,3 | **0,2** | 0,4 | 0,2 | 0,2 |
| Pandar64, mặt đất ngoài đường | 1–10 m | 122 | 84,8 | 13,2 | 13,0 | 10,3 | 14,1 | **9,1** | 12,3 |
| Pandar64, vật trên mặt đất | 1–10 m | 396 | 26,0 | 24,9 | 25,0 | 25,0 | **24,5** | 24,7 | 24,6 |

Với phương pháp đề xuất (`nvs_check.md`): Pandar64 mặt đường 1–10 m sai **0,1%** (`base`: 64,4%, `D+G`: 0,1%) và mặt đất ngoài đường 1–10 m sai **7,6%** (`base`: 84,8%, `D+G`: 13,0%).

- Kết luận về độ sâu **không phải do cách đo**: so với điểm lidar thật, pixel đường 1–10 m sai từ 32–64% xuống tối đa 0,1–0,3%. Sai số tương đối trung vị của D+G và đề xuất ở 1–10 m là 0,8–0,9% (`base`: 60,8%).
- **Vật trên mặt đất gần như không đổi** (25,8% so với 24,4–24,6%), đúng như thiết kế, vì các ràng buộc chỉ nhắm vào mặt đất. Phần lớn lỗi ở đây có thể do vật chuyển động (điểm lidar trên chúng không bị loại) và độ sâu lẫn biên vật.

**Bảng 9.** Lidar do model render, frame đánh giá (các cấu hình ablation mở rộng lấy từ commit `a9781a2`; kết quả `base`, `D+G`, `Đề xuất` hiện tại ghi ở Bảng 4).

| | SplatAD | D+O | D+G+O | D+G+O+P | D+G | D+G+O′ | D+O′ | D+G+O′+M | SplatAD+M | **Đề xuất** |
|---|---|---|---|---|---|---|---|---|---|---|
| Sai số độ sâu kỳ vọng, trung vị (L2) ↓ | 0,0241 | 0,0215 | 0,0203 | 0,0217 | 0,0191 | 0,0200 | 0,0208 | 0,0200 | 0,0236 | **0,0177** |
| Sai số độ sâu trung vị, trung vị (L2) ↓ | 0,0187 | 0,0163 | 0,0156 | 0,0174 | 0,0159 | 0,0158 | 0,0164 | 0,0158 | 0,0186 | **0,0155** |
| Chamfer, độ sâu trung vị ↓ | 2,53 | 2,73 | 2,58 | 2,55 | 2,39 | 2,41 | 2,93 | 2,71 | **2,26** | 2,70 |
| RMSE cường độ ↓ | 0,0608 | 0,0617 | 0,0614 | 0,0617 | 0,0611 | 0,0615 | 0,0618 | 0,0615 | **0,0606** | 0,0613 |
| Độ chính xác ray drop ↑ | 0,948 | 0,946 | 0,947 | 0,948 | **0,948** | 0,947 | 0,946 | 0,947 | 0,947 | 0,946 |

- **Lidar không kém đi**: đề xuất giảm sai số độ sâu kỳ vọng 26% so với SplatAD (`0,0177` so với `0,0238` ở Bảng 4); cường độ và ray drop gần như không đổi (chênh dưới 1%). Chamfer dao động giữa các model hơn 10%, nên không dùng để kết luận.

**Phép đo không dùng được:** PSNR mặt đường khi dịch làn, so với ảnh thật được warp sang. Mức trần (warp ảnh thật sang frame kề) là 25,4 dB, mà **mọi** model đều đạt 26–27 dB ở mọi khoảng dịch, tức phép đo đã bão hoà. Bản đo này cũng chưa xử lý rolling shutter. Vì vậy chúng tôi không dùng nó để xếp hạng.

---

## 7. Ablation và phân tích

### 7.1 Giám sát độ sâu là thành phần quyết định

**Bảng 10.** Mặt đường 0–10 m, frame đánh giá. Thấp hơn là tốt hơn.

| Camera | Pixel sai >15%: SplatAD | D+O | D+G+O | D+G+O+P | G+O+P | Mảng sáng: SplatAD | D+O | D+G+O | D+G+O+P | G+O+P |
|---|---|---|---|---|---|---|---|---|---|---|
| front | 45,0% | 0,2% | **0,1%** | 0,3% | 95,6% | 30,4% | **0,0%** | **0,0%** | **0,0%** | 92,8% |
| left | 76,9% | 0,2% | **0,1%** | **0,1%** | 91,1% | 66,4% | **0,0%** | **0,0%** | **0,0%** | 85,7% |
| right | 65,8% | 1,1% | **0,3%** | **0,3%** | 96,2% | 53,5% | **0,0%** | **0,0%** | **0,0%** | 94,0% |

**Bảng 11.** Pixel đường sai >15% theo khoảng cách (front_camera không có pixel đường trong 0–5 m).

| Camera | Khoảng cách | SplatAD | D+O | D+G+O | D+G+O+P | G+O+P |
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

Trên clip đủ 6 camera (trung bình theo ảnh đánh giá, đường 0,5–40 m), tỉ lệ sai >15% là 57,5% (SplatAD), 0,6% (D+O), 0,4% (D+G+O+P); AbsRel là 404%, 1,7% và 2,0%.

- Mọi cấu hình có D đều **đạt tiêu chí độ sâu** trên cả 3 camera: lỗi giảm ít nhất 60 lần, và mảng sáng biến mất.
- Lỗi còn lại tập trung ở right_camera 10–40 m (5–9%) và **gần như bằng nhau ở mọi cấu hình**. Giả thuyết: đây là lỗi của phép đo, do cây và xe che mặt đường, mask và bản đồ độ cao kém chính xác ở đó. Ảnh độ phẳng của right_camera cho thấy có vật che như vậy, nhưng giả thuyết chưa được kiểm chứng.
- **Bỏ D thì thất bại.** G+O+P giữ mọi thành phần khác nhưng bỏ D. Kết quả **tệ hơn cả SplatAD**: 91–96% pixel sai, 86–94% là mảng sáng. Trong khi đó, hình học từng Gaussian vẫn "đẹp": dày 1,3 mm, lệch pháp tuyến 1°, độ đục 1,0 (Bảng 12).

![SplatAD gốc trên mặt đường](figs/hinh3_splatad_goc.png)
*Hình 3. Cấu hình SplatAD gốc (`base`, không có D), `front_camera`, frame đánh giá 20. Hàng trên: ảnh thật + mask đường, độ sâu render ED, độ sâu khi tắt Gaussian dưới đất. Hàng dưới: độ sâu tham chiếu, độ đục tích luỹ, phần độ đục từ Gaussian dưới đất. Mặt đường lộ mảng sáng báo xa và vỡ nặng khi tắt Gaussian dưới đất (0–10 m: 68% sai, 72% báo xa).*

![Có giám sát độ sâu](figs/hinh4_de_xuat.png)
*Hình 4. Cùng frame 20 với phương pháp đề xuất (`r13`, có D): độ sâu mặt đường tăng đều theo khoảng cách, giữ bề mặt kín ngay cả khi tắt Gaussian dưới đất.*

**Cách giải thích** (phù hợp với số liệu, nhưng chưa có thí nghiệm tách riêng):
- Camera nhìn mặt đường ở góc **rất xiên**: camera cao khoảng 2 m, mặt đường cách 5–10 m.
- Gaussian mặt đường khi có G là những tấm dày khoảng 1 mm, cạnh khoảng 2 cm, nằm ngang. Nhìn xiên, mỗi tấm chỉ chiếm một dải rất mảnh trên ảnh, nên tia camera dễ lọt qua khe giữa chúng.
- Không có D, loss ảnh vẫn được thoả mãn bằng cách lấy màu từ Gaussian ở rất xa phía sau. Đây là lời giải rẻ nhất cho model.
- Ở SplatAD, Gaussian mặt đường xoay ngẫu nhiên (lệch pháp tuyến 61°), nên nhìn xiên vẫn che được nhiều hơn. Vì vậy SplatAD đỡ tệ hơn G+O+P.
- D chặn đúng lời giải rẻ nhất đó, vì nó phạt trọng số nằm sau mặt đường.

**Hệ quả cho thiết kế:** prior hình học kiểu AutoSplat [3], RoGS [9] **không thay được** giám sát độ sâu trên tia camera, ít nhất với góc nhìn xiên của camera xe. Hai thứ phải đi cùng nhau.

### 7.2 Loss hình học G

**Bảng 12.** Gaussian ở lớp sát mặt đất (±0,3 m) và Gaussian mặt đường.

| | SplatAD | D+O | D+G+O | D+G+O+P | G+O+P |
|---|---|---|---|---|---|
| Gaussian dưới đất > 0,5 m | 66 019 | 18 999 | 17 943 | 18 092 | 15 690 |
| Lớp sát đất: số Gaussian | 1,75 tr | 3,16 tr | 3,20 tr | 3,19 tr | 3,13 tr |
| Lớp sát đất: độ đục trung vị | 0,22 | 1,00 | 1,00 | 1,00 | 1,00 |
| Mặt đường: độ dày trung vị | 2,3 mm | 1,2 mm | 1,1 mm\* | 1,0 mm | 1,3 mm\* |
| Mặt đường: lệch pháp tuyến **từng Gaussian**, trung vị | 61,4° | 63,3° | 1,3°\* | 1,2° | 1,0°\* |
| Mặt đường: cách mặt đường, trung vị | 2,3 cm | 2,2 cm | 1,8 cm\* | **0,0 cm** | 0,0 cm\* |

\* Đo trong lúc huấn luyện, cùng định nghĩa.

**Bảng 13.** Bề mặt **render** trên frame đánh giá, đường 1–30 m, gộp front, left, right. Thấp hơn là tốt hơn.

| Chỉ số | Dịch làn | SplatAD | D+O | D+G+O | D+G+O+P | G+O+P |
|---|---|---|---|---|---|---|
| Độ cao lệch mặt đất thật, trung vị (cm) | 0 m | 34,7 | **1,6** | **1,6** | 2,2 | 239,2 |
| | 3 m | 50,9 | 3,8 | **3,4** | 4,0 | 242,6 |
| Độ cao lệch mặt đất thật, p90 (cm) | 0 m | 593,7 | 5,5 | **5,3** | 6,1 | 1178,9 |
| | 3 m | 671,5 | 19,0 | 20,1 | **16,0** | 1211,9 |
| Độ gồ ghề R, trung vị (cm) | 0 m | 8,51 | 0,45 | **0,44** | 0,61 | 90,53 |
| | 3 m | 12,38 | 0,73 | **0,58** | 0,81 | 89,80 |
| Lệch pháp tuyến bề mặt render, trung vị (°) | 0 m | 62,2 | 52,9 | **5,4** | 5,9 | 8,0 |
| | 3 m | 64,7 | 51,7 | **5,7** | 6,9 | 7,9 |
| Độ sâu sai >15% (%) | 0 m | 59,0 | 1,3 | **1,0** | 1,2 | 92,6 |
| | 3 m | 65,4 | 6,5 | 7,0 | **4,4** | 91,6 |

Tỉ lệ "thủng" (độ đục < 0,95) gần 0% ở **mọi** cấu hình, kể cả G+O+P, nên chỉ số này không phân biệt được gì và không được dùng để kết luận.

- **D cho độ cao render đúng nhưng chưa cho pháp tuyến đúng.** Với D+O, từng Gaussian vẫn xoay tuỳ ý (63°) và pháp tuyến bề mặt render vẫn sai (53°).
- **G là đủ để sửa pháp tuyến:** D+G+O đạt 5,4° ở bề mặt render, không cần điểm giả hay neo.
- **Cần phân biệt hai con số.** 1,2° của D+G+O+P là pháp tuyến *từng Gaussian*; bề mặt render của nó lệch 5,9°.
- **Điểm giả + neo không làm bề mặt phẳng hơn ở tư thế thật.** So cặp theo frame, dịch 0 m, D+G+O+P − D+O: độ gồ ghề +0,15 cm (khoảng tin cậy 95%: 0,13 đến 0,17), độ cao lệch +0,45 cm (0,16 đến 0,62). Tức có P thì kém hơn, dù cả hai đều dưới 1 cm. D+G+O+P cũng kém D+G+O ở mức tương tự.

### 7.3 Độ kín của mặt đường

𝓛_D ràng buộc độ sâu **kỳ vọng**, không ràng buộc từng tia phải dừng ở mặt đường. Chúng tôi kiểm tra điều này bằng hai phép đo.

**Bảng 14.** Mặt đường 0–10 m, frame đánh giá. "Độ đục dưới đất" là phần độ đục trung bình của tia do Gaussian dưới đất đóng góp.

| Camera | Chỉ số | SplatAD | D+O | D+G+O | D+G+O+P | G+O+P |
|---|---|---|---|---|---|---|
| front | Pixel sai, bình thường | 45,0% | 0,2% | 0,1% | 0,3% | 95,6% |
| | Pixel sai, tắt Gaussian dưới đất | 82,7% | **21,2%** | 38,2% | 56,6% | 96,1% |
| | Độ đục dưới đất | 12,4% | **5,2%** | 6,1% | 8,8% | 9,2% |
| left | Pixel sai, tắt Gaussian dưới đất | 92,0% | **12,9%** | 24,6% | 44,1% | 92,9% |
| | Độ đục dưới đất | 13,7% | **1,2%** | 1,5% | 2,7% | 5,5% |
| right | Pixel sai, tắt Gaussian dưới đất | 89,8% | **26,0%** | 43,0% | 73,2% | 96,8% |
| | Độ đục dưới đất | 17,1% | 3,0% | **2,6%** | 5,2% | 7,5% |

**Bảng 15.** Phần trọng số của tia đường nằm **sau** mặt đường (%, frame đánh giá, 6 camera).

| Khoảng cách | SplatAD | D+O | D+G+O | D+G+O+P | G+O+P | D+G | D+G+O′ | D+O′ | D+G+O′+M | SplatAD+M | **Đề xuất** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1–10 m | 18,7 | 1,6 | 1,5 | 2,9 | 30,3 | 1,3 | 1,5 | 1,6 | 1,5 | 18,5 | **1,1** |
| 10–30 m | 6,4 | **0,9** | 1,2 | 2,4 | 15,0 | 1,0 | 1,2 | **0,9** | 1,1 | 6,3 | – |

- Mọi cấu hình có D đều rò **ít hơn** SplatAD: 1–9% độ đục nằm dưới đất, so với 12–17%.
- Tắt Gaussian dưới đất thì 13–73% pixel sai trở lại. **Phép đo này phóng đại độ rò.** gsplat xếp Gaussian theo độ sâu của *tâm*, nên một phần "Gaussian dưới đất" thực ra được trộn **trước** mặt đường; tắt chúng đi là phá chính lớp mặt đường. Thêm vào đó, một ít trọng số ở rất xa cũng kéo độ sâu trung bình lệch nhiều. Phần trọng số sau mặt đường (Bảng 15) là phép đo đúng hơn.
- **G một mình không gây rò.** D+G có G mà kín ngang hoặc hơn D+O ở cả hai phép đo. Phần rò thêm đi cùng P: thêm P vào D+G+O làm trọng số sau mặt đường tăng từ 1,5% lên 2,9%, thêm P vào D+G làm tăng từ 1,3% lên 3,9% (mục 7.5). Chưa tách được neo với điểm giả.
- **D+G kín nhất ở gần xe dù không miễn phạt độ đục**: 1,3% trọng số sau mặt đường; tắt Gaussian dưới đất chỉ làm 21 / 12 / 20% pixel sai (front / left / right; ngưỡng 30%). Phương pháp đề xuất kín hơn nữa: 1,1%, và 11 / 10 / 20%.
- Theo tiêu chí độ kín, D+G, D+G+O′, D+O′ và D+O đạt. D+G+O, D+G+O+P, D+G+O′+M và D+G+P trượt phép tắt (lần lượt 25–43%, 44–73%, 19–38%, 37–46%). D+G+P còn trượt cả trọng số sau mặt đường (3,9%).

### 7.4 Miễn phạt độ đục (O) làm ảnh kém đi

Thiết kế ban đầu (nhóm 1) miễn regularizer độ đục cho lớp sát mặt đất, với lý do để lớp mặt đường được phép đục hẳn. Nhóm 1 đạt độ sâu nhưng ảnh kém đi.

**Bảng 16.** Chất lượng ảnh nhóm 1, mọi ảnh đánh giá của 6 camera. ↑: cao hơn là tốt hơn; ↓: thấp hơn là tốt hơn.

| Chỉ số | SplatAD | D+O | D+G+O | D+G+O+P | G+O+P |
|---|---|---|---|---|---|
| PSNR ↑ (dB) | **24,17** ± 2,24 | 23,89 | 23,95 | 23,99 | 24,00 |
| SSIM ↑ | **0,699** ± 0,107 | 0,690 | 0,692 | 0,694 | 0,692 |
| LPIPS ↓ | **0,262** ± 0,057 | 0,281 | 0,287 | 0,287 | 0,282 |
| FID dịch làn 2 m ↓ | 82,8 | 85,0 | 82,9 | **82,5** | 84,1 |
| FID dịch làn 3 m ↓ | 101,9 | 101,0 | 98,8 | **98,6** | 101,6 |
| FID nâng camera 1 m ↓ | 102,2 | 101,5 | 99,0 | 99,5 | **97,4** |
| FID dịch actor ↓ | **68,7** | 70,7 | 70,0 | 72,1 | 69,9 |
| FID xoay actor ↓ | **73,0** | 76,7 | 73,5 | 76,1 | 74,9 |

(± là độ lệch chuẩn giữa các ảnh của SplatAD.)

**Bảng 17.** So cặp PSNR theo ảnh với SplatAD (clip 6 camera, nửa độ phân giải; nên số tuyệt đối cao hơn Bảng 16). Trong ngoặc: khoảng tin cậy 95%.

| | Ảnh đánh giá, toàn ảnh | Ảnh đánh giá, vùng đường | Ảnh huấn luyện, toàn ảnh |
|---|---|---|---|
| D+O − SplatAD (dB) | −0,33 (−0,36 đến −0,30) | −0,14 (−0,23 đến −0,06) | −0,95 (−1,03 đến −0,88) |
| D+G+O+P − SplatAD (dB) | −0,23 (−0,27 đến −0,18) | 0,00 (−0,10 đến 0,11) | −0,95 (−1,03 đến −0,87) |
| D+G+O+P − D+O (dB) | +0,10 (0,08 đến 0,12) | +0,14 (0,03 đến 0,25) | −0,01 (−0,04 đến 0,03) |

- **Mức giảm ảnh là nhất quán trong scene này.** D+O kém SplatAD ở 99% ảnh đánh giá, D+G+O+P kém ở 86%, và khoảng tin cậy không chứa 0.
- PSNR mất chủ yếu **ngoài mặt đường**; ở vùng đường, D+G+O+P ngang SplatAD.
- PSNR trên ảnh **huấn luyện** cũng giảm 0,95 dB, tức model khớp ảnh kém đi, không chỉ tổng quát hoá kém.
- Theo tiêu chí PSNR front_camera (giảm ≤ 0,3 dB): D+G+O+P giảm 0,24 dB, **đạt**; D+O giảm 0,36 dB, trượt; D+G+O giảm 0,30 dB, trượt sát ngưỡng.
- LPIPS tăng khoảng 0,02 ở mọi cấu hình nhóm 1, và FID khi dịch hoặc xoay actor tăng 0,5–4 điểm.

Nhóm 2 kiểm tra giả thuyết: mọi model đều chạm trần 5 triệu Gaussian, nên việc miễn phạt độ đục ở lớp sát đất có thể hút ngân sách Gaussian khỏi phần còn lại của cảnh.

**Bảng 18.** Số Gaussian theo vùng trong checkpoint (triệu; mọi model chạm trần 5 triệu). Không liệt kê Gaussian của actor, Gaussian dưới đất và Gaussian ngoài bản đồ độ cao.

| Vùng | SplatAD | D+O | D+G+O | D+G+O+P | G+O+P | **D+G** | D+G+O′ | D+O′ | D+G+O′+M | SplatAD+M |
|---|---|---|---|---|---|---|---|---|---|---|
| Sát mặt đất (±0,3 m), trên ô đường | 1,05 | 1,66 | 1,77 | 1,75 | 1,67 | **0,90** | 2,71 | 2,61 | 2,91 | 1,16 |
| Sát mặt đất (±0,3 m), ngoài ô đường | 0,80 | 1,75 | 1,67 | 1,68 | 1,72 | **0,89** | 0,56 | 0,57 | 0,52 | 0,81 |
| Cao hơn mặt đất trên 0,3 m | 1,84 | 0,87 | 0,84 | 0,85 | 0,87 | **1,91** | 0,96 | 1,02 | 0,92 | 1,89 |
| Gaussian có độ đục < 0,005 (%) | 23,5 | 4,7 | 4,4 | 4,6 | 4,6 | **27,1** | 6,5 | 7,5 | 0,9 | 7,4 |

**Bảng 19.** Nhóm 2 so với tiêu chí đặt trước. **Đậm**: đạt; ✗: trượt. Chỉ số ảnh tính trên mọi ảnh đánh giá của 6 camera.

| | Ngưỡng | SplatAD | D+G+O | D+G | D+G+O′ | D+O′ | D+G+O′+M | SplatAD+M |
|---|---|---|---|---|---|---|---|---|
| PSNR (dB) | giảm ≤ 0,3 | 24,17 | **23,95** | **24,19** | **23,94** | **23,93** | **24,03** | **24,20** |
| PSNR front_camera, so với SplatAD (dB) | giảm ≤ 0,3 | – | −0,30 ✗ | **+0,02** | −0,41 ✗ | **−0,23** | **−0,22** | **+0,04** |
| LPIPS, so với SplatAD | tăng ≤ 0,01 | 0,2617 | +0,0249 ✗ | +0,0110 ✗ | +0,0126 ✗ | **+0,0081** | +0,0124 ✗ | **−0,0046** |
| SSIM | – | 0,699 | 0,692 | 0,704 | 0,692 | 0,690 | 0,693 | 0,702 |
| FID dịch làn 2 m | không tăng | 82,8 | 82,9 ✗ | **79,1** | **80,8** | 83,0 ✗ | **81,5** | **82,2** |
| FID dịch làn 3 m | không tăng | 101,9 | **98,8** | **97,1** | **97,0** | **99,7** | **98,5** | 102,1 ✗ |
| FID nâng camera 1 m | – | 102,2 | 99,0 | 94,6 | 97,7 | 103,4 | 98,8 | 98,2 |
| FID dịch / xoay actor | – | 68,7 / 73,0 | 70,0 / 73,5 | 65,8 / 72,1 | 69,1 / 74,5 | 68,8 / 73,7 | 68,5 / 74,4 | 66,8 / 72,0 |
| Pixel đường sai >15%, 0–10 m, front / left / right (%) | giảm ≥ một nửa | 45 / 77 / 66 | **0,1 / 0,1 / 0,3** | **0,0 / 0,1 / 0,2** | **0,1 / 0,1 / 0,2** | **0,2 / 0,1 / 0,2** | **0,1 / 0,1 / 0,2** | 47 / 79 / 65 ✗ |
| Pixel sai khi tắt Gaussian dưới đất (%) | ≤ 30 | 83 / 92 / 90 | 38 / 25 / 43 ✗ | **21 / 12 / 20** | **26 / 20 / 29** | **22 / 14 / 22** | 38 / 19 / 30 ✗ | 83 / 93 / 89 ✗ |
| Trọng số sau mặt đường, 1–10 m (%) | ≤ 3 | 18,7 | **1,5** | **1,3** | **1,5** | **1,6** | **1,5** | 18,5 ✗ |
| Lệch pháp tuyến bề mặt render, trung vị (°) | – | 62,2 | 5,4 | 4,8 | 5,9 | 55,0 | 6,1 | 62,1 |

**Bảng 20.** So cặp PSNR theo ảnh (120 ảnh đánh giá, front / left / right, độ phân giải đầy đủ). Trong ngoặc: khoảng tin cậy 95%.

| Hiệu | Toàn ảnh (dB) | Vùng đường (dB) |
|---|---|---|
| D+O − SplatAD | −0,25 (−0,28 đến −0,21) | −0,27 (−0,36 đến −0,14) |
| D+G+O − SplatAD | −0,15 (−0,18 đến −0,11) | +0,01 (−0,05 đến +0,11) |
| D+G+O+P − SplatAD | −0,10 (−0,14 đến −0,06) | −0,02 (−0,11 đến +0,11) |
| **D+G − SplatAD** | **+0,03** (0,00 đến +0,09) | **+0,25** (+0,19 đến +0,34) |
| D+G+O′ − SplatAD | −0,17 (−0,20 đến −0,14) | −0,25 (−0,31 đến −0,15) |
| D+O′ − SplatAD | −0,15 (−0,17 đến −0,11) | −0,20 (−0,27 đến −0,11) |
| D+G+O′+M − SplatAD | −0,09 (−0,10 đến −0,06) | −0,07 (−0,12 đến +0,01) |
| SplatAD+M − SplatAD | +0,03 (+0,01 đến +0,05) | 0,00 (−0,04 đến +0,05) |
| D+G − D+G+O (chỉ khác O) | +0,18 (+0,14 đến +0,24) | +0,24 (+0,18 đến +0,29) |
| D+G+P − SplatAD | +0,08 (+0,05 đến +0,11) | +0,21 (+0,15 đến +0,32) |
| D+G+P − D+G (thêm P) | +0,04 (0,00 đến +0,07) | −0,04 (−0,11 đến +0,04) |
| D+G+P − D+G+O+P (chỉ khác O) | +0,18 (+0,14 đến +0,22) | +0,23 (+0,17 đến +0,31) |

**Bảng 21.** Chất lượng ảnh tách vùng (6 camera).

| | SplatAD | D+O | D+G+O | D+G+O+P | **D+G** | D+G+O′ | D+O′ | D+G+O′+M | SplatAD+M |
|---|---|---|---|---|---|---|---|---|---|
| PSNR vùng đường | 28,18 | 28,05 | 28,25 | 28,19 | **28,52** | 27,99 | 28,00 | 28,18 | 28,22 |
| PSNR ngoài đường | 23,22 | 22,90 | 22,94 | 22,99 | 23,18 | 22,98 | 22,96 | 23,05 | **23,26** |
| dLPIPS vùng đường | 0,1054 | 0,1035 | 0,1105 | 0,1111 | 0,1179 | 0,1025 | **0,0974** | 0,1025 | 0,1036 |
| dLPIPS ngoài đường | 0,1585 | 0,1795 | 0,1783 | 0,1778 | 0,1571 | 0,1740 | 0,1745 | 0,1739 | **0,1557** |

- **O là nguyên nhân chính làm ảnh kém đi.** D+G khác D+G+O đúng ở O, và lấy lại 0,24 dB PSNR trên mọi ảnh; LPIPS giảm 0,014; dLPIPS ngoài đường giảm từ 0,1783 xuống 0,1571 (SplatAD: 0,1585). Số Gaussian cao hơn mặt đất hồi từ 0,84 lên 1,91 triệu.
- **O cũng không cần cho độ kín.** Bỏ O, mặt đường còn kín hơn (Bảng 15), dù độ đục trung vị của lớp sát đất chỉ 0,21 (D+G+O: 1,00). D đã đủ để giữ trọng số ở mặt đường.
- **Thu hẹp phạm vi miễn phạt không giải quyết được vấn đề.** Với O′ (chỉ miễn trên ô đường), Gaussian ngoài ô đường giảm thật (1,67 → 0,56 triệu), nhưng chúng dồn vào chính mặt đường (2,71 triệu). Phần cao hơn mặt đất chỉ hồi lên 0,96 triệu, và ảnh không khá hơn. Cơ chế phù hợp với số liệu: MCMC thêm Gaussian theo độ đục, nên **vùng nào được miễn phạt thì vùng đó hút ngân sách**, bất kể ở đâu.
- **MCMC dài hơn (M)** giúp SplatAD một ít (LPIPS −0,005; Gaussian chết 23,5% → 7,4%), nhưng hầu như không giúp D+G+O′ ở LPIPS, và làm mặt đường rò hơn ở phép tắt.
- **Không cấu hình nào của nhóm 2 đạt đủ tiêu chí.** D+G vượt ngưỡng LPIPS 0,0010. D+O′ trượt FID dịch 2 m 0,2 điểm (gần như chắc chắn trong nhiễu), nhưng mặt đường của nó không phẳng (pháp tuyến lệch 55°) và PSNR giảm. Một biến thể D+G với λ của G nhỏ hơn không được chạy, vì nó chỉ nhằm qua ngưỡng 0,001 trên chính tập đánh giá đã dùng để so các cấu hình.

**Vì sao LPIPS của D+G vẫn tăng.** Toàn bộ phần tăng nằm ở mặt đường: dLPIPS đường +0,0125, ngoài đường −0,0014, lớn nhất ở front_camera (+0,033 trên đường). Nhựa đường của D+G mịn hơn SplatAD, khớp với hai số liệu:
- Trên ô đường, D+G còn 0,67 triệu Gaussian có độ đục > 0,02 (SplatAD: 0,92 triệu), và chúng to hơn (hai cạnh trung vị 15,5 × 55,6 mm so với 12,3 × 41,3 mm).
- G làm mịn mặt đường trong cả hai cặp so sánh: từ D+O sang D+G+O, dLPIPS đường tăng 0,0070; từ D+O′ sang D+G+O′, tăng 0,0051.

![So sánh ảnh và độ sâu](figs/hinh5_so_sanh.png)
*Hình 5. `front_camera`, frame đánh giá 20: so sánh ảnh thật (GT), `base` (SplatAD), `r1` (D+G) và `r13` (Đề xuất). Hàng trên: ảnh RGB ở tư thế gốc; hàng giữa: độ sâu render (mặt đường của `base` có các mảng sáng báo xa, trong khi `r1` và `r13` chuyển màu đều theo khoảng cách); hàng dưới: ảnh render khi dịch làn 2 m.*

Tuy vậy, vân "thật" của SplatAD cũng không hẳn đúng: nó gồm nhiều Gaussian hình kim (Hình 5), và LPIPS ưa vân nhiễu hơn vân mịn. Chưa có phép đo nào tách hai yếu tố này. Phương pháp đề xuất thừa hưởng đặc điểm này, và LPIPS tăng thêm (+0,0148).

### 7.5 Điểm khởi tạo giả và neo mềm (P)

**Bảng 22.** Thành phần nào của prior hình học thật sự cần.

| Câu hỏi | Bằng chứng | Kết luận |
|---|---|---|
| G có tác dụng? | Lệch pháp tuyến bề mặt render 52,9° (D+O) → 5,4° (D+G+O) | **Có**, tạo gần hết phần cải thiện pháp tuyến |
| P giúp độ sâu gần xe? | 0–10 m: D+G+O 0,1 / 0,1 / 0,3%, D+G+O+P 0,3 / 0,1 / 0,3% (front / left / right) | Không thấy |
| P giúp bề mặt phẳng hơn? | Độ gồ ghề 0,44 cm (D+G+O), 0,61 cm (D+G+O+P) ở tư thế thật | Không, hơi kém hơn |
| P giúp khi dịch làn xa? | Dịch 3 m, sai >15%: right 16,9% (D+G+O), 9,2% (D+G+O+P); front, left bằng nhau | **Có, ở right_camera**, rõ nhất ở 4 frame đầu |
| P giúp ảnh? | PSNR 23,95 và 23,99; LPIPS bằng nhau | Không rõ |

Điểm giả và neo luôn bật cùng nhau, nên chưa tách được phần nào có lợi ở right_camera. Điểm giả chỉ có 2 694 điểm (97,1% ô đường đã có lidar), nên tác dụng của nó trong scene này vốn bị giới hạn.

Nhóm 3 kiểm tra P khi không miễn phạt độ đục (D+G+P).

**Bảng 23.** D+G+P so với tiêu chí đặt trước. **Đậm**: tốt nhất trong bốn cấu hình.

| | Ngưỡng | SplatAD | D+G+O+P | D+G | D+G+P |
|---|---|---|---|---|---|
| PSNR / PSNR vùng đường (dB) | giảm ≤ 0,3 | 24,17 / 28,18 | 23,99 / 28,19 | 24,19 / **28,52** | **24,22** / 28,50 |
| LPIPS, so với SplatAD | tăng ≤ 0,01 | **0,2617** | +0,0249 ✗ | +0,0110 ✗ | +0,0171 ✗ |
| dLPIPS vùng đường / ngoài đường | – | **0,1054** / 0,1585 | 0,1111 / 0,1778 | 0,1179 / **0,1571** | 0,1229 / 0,1584 |
| FID dịch làn 2 m / 3 m | không tăng | 82,8 / 101,9 | 82,5 / 98,6 | 79,1 / 97,1 | **78,9 / 95,2** |
| FID nâng camera 1 m | – | 102,2 | 99,5 | 94,6 | **93,8** |
| Pixel đường sai >15%, 0–10 m, front / left / right (%) | giảm ≥ một nửa | 45 / 77 / 66 | 0,3 / 0,1 / 0,3 | **0,0 / 0,1 / 0,2** | **0,0 / 0,1 / 0,2** |
| Pixel sai khi tắt Gaussian dưới đất (%) | ≤ 30 | 83 / 92 / 90 | 57 / 44 / 73 ✗ | **21 / 12 / 20** | 42 / 37 / 46 ✗ |
| Trọng số sau mặt đường, 1–10 m (%) | ≤ 3 | 18,7 ✗ | 2,9 | **1,3** | 3,9 ✗ |
| Độ cao lệch / lệch pháp tuyến bề mặt render, trung vị, tư thế thật | – | 34,7 cm / 62,2° | 2,2 cm / 5,9° | **1,2 cm / 4,8°** | 1,7 cm / 7,3° |
| Lidar render, sai số độ sâu kỳ vọng (L2) | – | 0,0241 | 0,0217 | **0,0191** | 0,0193 |

**Bảng 24.** right_camera, dịch trái 3 m, pixel sai >15% (%), trung bình theo frame. Mỗi ô: 4 frame đầu / 36 frame còn lại.

| | Không P | Có P |
|---|---|---|
| Có O | D+G+O: 88,4 / 8,9 | D+G+O+P: 38,6 / 5,9 |
| Không O | D+G: 85,7 / 12,6 | D+G+P: 33,4 / 15,8 |

- **So với D+G+O+P,** D+G+P có ảnh tốt hơn rõ: PSNR cao hơn 0,18 dB và cao hơn ở 85% số ảnh. Đổi lại, trọng số sau mặt đường (3,9% so với 2,9%) và pháp tuyến (7,3° so với 5,9°) kém hơn.
- **So với D+G,** D+G+P ngang về PSNR (khoảng tin cậy chứa 0), và FID dịch 3 m thấp hơn 1,9 điểm (chưa rõ có vượt nhiễu không). Độ kín, pháp tuyến và LPIPS đều kém hơn; phần LPIPS tăng thêm nằm ở vùng đường.
- **Ở 4 frame đầu, P giúp nhiều**, dù có O hay không. Đây là đầu cảnh: mỗi điểm đường chỉ được khoảng 11 ảnh huấn luyện thấy (cả tuyến đường: 19 ảnh), và D+G chỉ có 74 Gaussian/m² ở dải này (D+G+O+P: 254).
- **Ở 36 frame còn lại, lợi thế của D+G+O+P đi cùng O, không phải P.** D+G+P có P mà vẫn sai 15,8%. D+G − D+G+O là +3,8 điểm, nhưng khoảng tin cậy chứa 0 (−3,1 đến +9,4). D+G+P − D+G+O+P là +9,9 điểm (7,2 đến 13,0).
- **P không sửa được right_camera khi không có O.** D+G+P − D+G ở dịch 3 m là −2,4 điểm, khoảng tin cậy 95% từ −13,9 đến +5,7. D+G+P kém D+G+O+P 8,4 điểm (4,7 đến 12,1).
- **P đi kèm rò nhiều hơn và pháp tuyến xấu hơn** ở cả hai cặp. Trọng số sau mặt đường tăng từ 1,5 lên 2,9% (D+G+O → D+G+O+P) và từ 1,3 lên 3,9% (D+G → D+G+P). Pháp tuyến tăng từ 5,4 lên 5,9° và từ 4,8 lên 7,3°.

Vì vậy P không được giữ trong phương pháp đề xuất.

### 7.6 Cơ chế lỗi độ sâu khi dịch làn

**Hướng dịch quyết định camera nào yếu.** Lúc dịch trái 3 m, right_camera là camera duy nhất phải nhìn phần đường nó chưa từng thấy.

**Bảng 25.** Dịch trái 3 m: điểm đường (1–30 m) trong ảnh so với ảnh huấn luyện. Tính xấp xỉ: góc camera cố định, bỏ qua vật che.

| | front | left | right |
|---|---|---|---|
| Chính camera đó từng thấy điểm này khi huấn luyện | 99% | 100% | **25%** |
| Hướng nhìn lệch so với ảnh huấn luyện gần nhất, trung vị | 8° | 7° | **35°** |

Ở vị trí gốc, phần đường trong 0–3,4 m bên phải xe nằm dưới mép ảnh right_camera. Sau khi dịch, dải này chiếm **75%** số pixel đường của right_camera, mà chính camera này mới thấy 1%. Dải đó chỉ được các camera trước, sau và chéo thấy, chủ yếu theo hướng dọc đường, trong khi lúc dịch right_camera nhìn ngang đường (lệch khoảng 44°). Đối xứng lại, khi dịch phải, left_camera trở thành camera yếu (Bảng 5: D+G sai 78,7% ở 4 frame đầu). Điều này đúng như chúng tôi đã dự đoán trước khi đo hướng dịch phải.

**Bảng 26.** Gaussian mặt đường (độ đục > 0,02, cách mặt đất ≤ 0,3 m), đoạn giữa cảnh, theo dải ngang so với quỹ đạo xe.

| Dải | Cấu hình | Mật độ (/m²) | Cạnh dài trung vị (mm) | Diện tích do Gaussian dài > 20 cm | Độ cao so với mặt đất, p5 đến p95 (cm) |
|---|---|---|---|---|---|
| Phải 0–3,4 m | D+G | 249 | 63 | 57% | −9,2 đến +4,3 |
| | D+G+O+P | 439 | 30 | 16% | −0,6 đến +0,6 |
| | D+G+O | 461 | 28 | 37% | −5,7 đến +3,6 |
| | D+O′ | 699 | 21 | 36% | −7,7 đến +3,4 |
| | **Đề xuất** | 303 | 78 | 0,2% | −8,7 đến +4,0 |
| Trái 3,4–7 m | D+G | 513 | 48 | 33% | −6,4 đến +8,5 |
| | D+G+O+P | 591 | 31 | 6% | −1,9 đến +6,3 |
| | **Đề xuất** | 539 | 53 | 2,2% | −6,0 đến +8,3 |

- Ở dải chưa thấy, D+G thưa hơn D+G+O+P gần hai lần; ở dải nhìn rõ, hai cấu hình gần bằng nhau. Điều này phù hợp với việc D+G vẫn phạt độ đục, nên có ít Gaussian ở nơi ít được quan sát.
- Với phương pháp đề xuất, loss độ rộng giữ gần như mọi Gaussian mặt đường dưới 10 cm (p90 cạnh dài 98 mm), nên diện tích do Gaussian dài > 20 cm gần như bằng 0. Cạnh dài *trung vị* và mật độ lại cao hơn D+G (78 so với 63 mm; 303 so với 249/m²); chúng tôi chưa kiểm tra lý do. Ở đầu cảnh, dải phải 0–3,4 m, đề xuất có 116 Gaussian/m² (D+G: 74, D+G+O+P: 254).

**Chẩn đoán trực tiếp.** Chúng tôi đo tâm trung bình (theo trọng số render) của các Gaussian trên tia và phân bố trọng số theo loại Gaussian, ở các góc nhìn dịch làn.
1. **Lỗi của D+G là báo gần, và nằm hoàn toàn ở phương ngang.** Ở right_camera dịch trái 3 m, 4 frame đầu, 85% pixel sai. Tâm trung bình của Gaussian trên tia lệch về phía camera khoảng 0,6 m so với điểm tia chạm đất, còn phần lệch theo độ cao gần bằng 0. Gaussian mặt đường ở các pixel sai có trục lớn khoảng 42 cm, ở đầu cảnh khoảng 2 m. ED lấy độ sâu theo tâm Gaussian, nên Gaussian càng rộng và nhìn càng xiên thì độ sâu càng bị báo gần. Đây là lý do thêm loss độ rộng.
2. **Giới hạn độ rộng trong dải (W₀) làm lộ lỗi bên dưới.** Trong dải ±0,3 m, trục lớn p99 chỉ còn 10 cm, nhưng lỗi còn lại đổi dấu thành báo xa. Với D+G+W₀, khoảng 11,5 nghìn Gaussian rộng nằm sâu khoảng 1 m dưới mặt đường (độ đục 0,84) nhận 17–49% trọng số của tia đường. Chúng tạo thành một **lớp đỡ** che các lỗ của lớp mặt đường. Đây là lý do mở rộng loss độ rộng xuống dưới mặt đường (W), và lý do thử phạt Gaussian sâu (S).
3. **Xoá lớp đỡ thì tia lọt xa hơn.** Với D+G+W+S, lớp mặt đường nhận khoảng 90% trọng số. Khoảng 10% còn lại xuyên tới các Gaussian rộng, rất xa, ở ô không phải đường hoặc ngoài lưới ô đường. Chúng chỉ nhận khoảng 1% trọng số nhưng góp từ +35 đến +63 điểm phần trăm sai số. Kết quả là front_camera ở đúng tư thế thật cũng sai 9,6% (D+G+W₀: 0,1%). Mở rộng S ra cả ô không phải đường (D+G+W+S′) tệ hơn hẳn: right_camera dịch trái 3 m sai 52%, front_camera 16,6%. Khi mặt đường chưa kín, xoá thêm lớp đỡ chỉ làm tia lọt xa hơn. Đây là lý do cần giám sát độ sâu trực tiếp ở góc dịch (V).

Hai cấu hình khác: D+G+W₀+N kém D+G+W₀ (right_camera dịch trái 3 m: 63,6 / 13,1% ở 4 frame đầu / các frame sau). D+G+W+S+O′ chỉ tốt hơn D+G+W+S vừa phải.

### 7.7 Ablation các thành phần dịch làn: W, V và S

**Bảng 27.** Pixel đường sai >15% (%). "Front" là front_camera ở tư thế thật. "Lidar ngoài đường" là điểm Pandar64 thật trên mặt đất ngoài đường, 1–10 m.

| Cấu hình | Right dịch trái 3 m, 4 frame đầu | Right dịch trái 3 m, frame 4+ | Left dịch phải 3 m, 4 frame đầu | Right dịch phải 3 m, frame 4+ | Front | Lidar ngoài đường | LPIPS |
|---|---|---|---|---|---|---|---|
| D+G | 84,7 | 12,9 | 78,7 | 3,2 | 0,1 | 14,1 | **0,2727** |
| D+G+V | 89,2 | 19,1 | 90,8 | **2,9** | 0,0 | 7,4 | 0,2742 |
| D+G+W₀ | 38,0 | 7,5 | 32,0 | 3,1 | 0,1 | 10,1 | 0,2738 |
| D+G+W₀+V | 50,3 | 4,0 | 48,7 | 3,0 | 0,0 | 11,6 | 0,2741 |
| **D+G+W+V (đề xuất)** | 15,4 | 1,9 | 8,6 | 3,1 | 0,1 | 4,7 | 0,2765 |
| D+G+W+S | 30,5 | 13,8 | 17,8 | 3,8 | 9,6 | 5,5 | 0,2751 |
| D+G+W+S+V | **4,1** | **1,5** | **2,0** | 8,6 | 0,0 | **3,3** | 0,2770 |

- **Các thành phần có tác dụng và phụ thuộc lẫn nhau.** V đứng một mình vô dụng (D+G+V ≈ D+G): camera ảo chỉ phạt báo xa, còn lỗi của D+G là báo gần. V chỉ có ích khi đã có W (so đề xuất với D+G+W₀). D+G+W₀+V kém D+G+W₀ ở 4 frame đầu; chúng tôi chưa giải thích được điều này.
- **S có lợi lớn ở đầu cảnh nhưng gây một lỗi mới.** Ở right_camera dịch phải 3 m, frame 10–13, một dải đường xa (2–4 nghìn pixel) bị báo gần. Đây là bề mặt mịn, không phải Gaussian lơ lửng. Ở frame 10, D+G+W+S sai 94,6% và D+G+W+S+V sai 99,9%, trong khi D+G+W₀+V, đề xuất và D+G+V chỉ sai khoảng 4,8%. Cơ chế phù hợp với điểm 3 ở mục 7.6: S xoá lớp đỡ, trọng số rò sang các Gaussian rộng dưới ô bên cạnh nằm gần camera hơn theo tia, mà V không phạt báo gần. Riêng frame 13, mọi cấu hình đều sai khoảng 57%, nhiều khả năng do vật che thật.
- Ảnh gần như không đổi: PSNR của các cấu hình nhóm 4 nằm trong khoảng 24,13–24,21 dB. LPIPS tăng dần theo số thành phần.

**Vì sao chọn D+G+W+V thay vì D+G+W+S+V.** Hai cấu hình gần nhau về trung bình (Bảng 6), nhưng sai theo kiểu khác nhau. D+G+W+S+V tốt hơn rõ ở đầu cảnh (Bảng 5). Đổi lại, nó sai gần như toàn bộ một dải đường ở vài frame giữa cảnh, do S. D+G+W+V không có lỗi sập kiểu này, ít thành phần hơn, huấn luyện nhanh hơn (108 so với 280 phút trên GPU dùng chung), và ảnh ngang D+G+W+S+V. Chúng tôi ưu tiên cấu hình không có lỗi sập và dễ giải thích hơn, chấp nhận kém hơn ở đầu cảnh. Lựa chọn này dựa chủ yếu vào các frame 10–13 của một camera.

### 7.8 Chi phí

**Bảng 28.** Nhóm 1.

| | SplatAD | D+O | D+G+O | D+G+O+P | G+O+P |
|---|---|---|---|---|---|
| Thời gian/bước cuối (ms) | 118 | 126 | 133 | 132 | 128 |
| Thời gian huấn luyện (phút) | 103\* | 60 | 64 | 64 | 62\* |
| Tốc độ render đánh giá (FPS) | 34,6 | 33,8 | 35,1 | 35,0 | 35,2 |

\* SplatAD và G+O+P chạy trên GPU dùng chung với tiến trình của người khác, nên thời gian không so trực tiếp được.

- D+O, D+G+O và D+G+O+P chạy trên GPU không dùng chung. Hai cấu hình có G chậm hơn D+O khoảng 5% mỗi bước.
- So với SplatAD, ước chừng các ràng buộc tốn thêm 7–12% thời gian huấn luyện.
- Tốc độ render không đổi, vì các ràng buộc chỉ tác động lúc huấn luyện.
- Nhóm 2–4 chạy trên GPU dùng chung (huấn luyện 86–122 phút, render 15–18 FPS), nên không so được với bảng này. Không có lý do để chúng chậm hơn khi render, vì cùng 5 triệu Gaussian.
- Camera ảo thêm một lần render độ sâu ở 1/4 độ phân giải mỗi bước.

---

## 8. Hạn chế

1. **Một scene, một seed.** Mức cải thiện độ sâu (lỗi giảm ít nhất 60 lần) lớn hơn nhiều so với độ dao động thường gặp. Các chênh lệch nhỏ thì **chưa được kiểm tra bằng seed khác**: PSNR 0,1–0,3 dB, LPIPS 0,001–0,01, FID vài điểm, độ phẳng dưới 1 cm. Để hình dung cỡ dao động: SplatAD+M chỉ khác SplatAD ở lịch MCMC mà đã chênh 4 điểm FID nâng camera. Khoảng tin cậy ở các bảng so cặp chỉ gồm dao động giữa các frame.
2. **So nhiều cấu hình trên cùng tập đánh giá.** 19 cấu hình được so trên cùng các frame đánh giá. Phương pháp đề xuất được chọn **sau khi xem kết quả**, theo mục tiêu dịch làn đặt ra sau nhóm 2, nên các chênh lệch nhỏ có thể bị thiên vị theo hướng tốt.
3. **Chưa so trực tiếp với số liệu của bài báo SplatAD.** Bài báo báo cáo trên nhiều scene PandaSet; ở đây mới có scene 084. Điều kiện huấn luyện giống nhau, nhưng tập đánh giá khác.
4. **Ground truth độ sâu cùng kiểu với tín hiệu giám sát** (tia camera cắt bản đồ độ cao). Mục 6.3 đã kiểm tra bằng điểm lidar thật và cho cùng kết luận ở mặt đường. Còn lại hai điểm: PandarGT chỉ phủ 3 camera trước, và điểm lidar trên vật chuyển động không bị loại.
5. **Một số phép đo chỉ trên 3/6 camera** (front, left, right): độ sâu theo khoảng cách, độ phẳng và phép tắt Gaussian. Dịch làn chi tiết chỉ đo trên right_camera và left_camera; front_camera chỉ có các mức −3, 0, +3 m trong bộ 54 góc nhìn. Clip độ sâu 6 camera chỉ có cho SplatAD, D+O và D+G+O+P.
6. **Ablation chưa đủ.** Còn thiếu:
   - phần mở rộng xuống dưới mặt đường của W đứng riêng, và S đứng riêng;
   - O không có D (nên chưa tách lỗi của G+O+P);
   - điểm giả và neo tắt riêng từng cái;
   - D không có G, D+G với λ nhỏ hơn;
   - I đứng riêng (I bật trong mọi cấu hình có ràng buộc).
7. **LPIPS mặt đường.** Chưa tách được bao nhiêu phần LPIPS tăng là do mất vân thật, bao nhiêu là do mất vân nhiễu hình kim của SplatAD.
8. **Dịch làn ở đầu cảnh.** Ở 4 frame đầu, phương pháp đề xuất vẫn sai 15% pixel đường khi right_camera dịch trái 3 m, và 9% khi left_camera dịch phải 3 m. Góc nhìn tệ nhất sai 80% (right_camera, frame 1, dịch trái 2 m), dù camera ảo đã tập trong khoảng 0,5–2 m.
9. **Phụ thuộc SegFormer và lidar.** Mask đường sai, hoặc vùng không có lidar ở bất kỳ frame nào, sẽ cho D\* sai. Hộp 3D của xe chưa được trừ khỏi mask, nên vùng sát chân xe có thể nhận D\* sai.
10. **Thời gian huấn luyện của nhóm 2–4 không so được** với nhóm 1, vì chạy trên GPU dùng chung.
11. **Hai phép đo dịch làn khác nhau.**
    - Bảng 7 dùng phép đo bề mặt render, trung bình theo frame.
    - Bảng 5 tách 4 frame đầu, và tính cả pixel không có bề mặt là sai.

    Hai cách cho cùng kết quả: với D+G ở right_camera dịch trái 3 m, 19,9% theo Bảng 7 và khoảng 20% theo Bảng 5; với đề xuất, 3,3% theo Bảng 7 và 15,4% × 4/40 + 1,9% × 36/40 ≈ 3,2% theo Bảng 5.

---

## 9. Kết luận

Độ sâu mặt đường gần xe của SplatAD sai nặng do **lớp mặt đường bị rò**, một lỗi mà chỉ số ảnh không phát hiện được. Giám sát độ sâu dày D\* trên pixel đường của camera, với D\* tính từ bản đồ độ cao lidar, sửa gần hết lỗi này ở tư thế camera thật: pixel sai giảm từ 45–77% xuống 0,0–0,2%. Kết luận giữ nguyên khi đo bằng điểm lidar thật không dùng khi huấn luyện.

Về các thành phần:
- **Giám sát độ sâu D là bắt buộc.** Bỏ D thì kết quả tệ hơn cả SplatAD gốc, dù hình học từng Gaussian vẫn đẹp.
- **Loss hình học G cần nếu muốn mặt đường phẳng:** pháp tuyến bề mặt render giảm từ 62° xuống khoảng 5°. G không cần nếu chỉ cần độ sâu đúng (D+O′: pháp tuyến lệch 55°).
- **Loss độ rộng W và camera ảo V cần cho độ sâu khi dịch làn,** và phải đi cùng nhau. Lỗi dịch làn khi chỉ có D+G là lỗi báo gần, do Gaussian mặt đường quá rộng. Giới hạn độ rộng làm lộ một lớp Gaussian dưới mặt đường đang che lỗ, nên cần thêm giám sát độ sâu ở góc dịch.
- **Không nên dùng:**
  - miễn phạt độ đục cho mặt đường: hút ngân sách Gaussian khỏi phần còn lại của cảnh và làm ảnh kém đi;
  - điểm khởi tạo giả và neo mềm: chỉ giúp đầu cảnh, và đi kèm rò nhiều hơn;
  - phạt Gaussian sâu dưới mặt đường: sửa thêm đầu cảnh nhưng gây lỗi sập ở giữa cảnh.

So với SplatAD:
- giảm pixel đường sai ở 0–10 m từ 60,7% xuống 0,1%, và trên 54 góc nhìn dịch làn từ 65,4% xuống 13,8% (trung vị từ 70,7% xuống 1,1%);
- giảm trọng số sau mặt đường từ 18,4% xuống 0,8%, và lệch pháp tuyến bề mặt render từ 61,6° xuống 4,7°;
- giảm sai số trên mặt đất ngoài đường, đo bằng lidar thật, từ 84,8% xuống 7,6%;
- giữ PSNR ngang SplatAD (24,20 so với 24,22 dB) và cải thiện FID dịch làn 3 m (99,1 so với 100,9);
- nhưng **làm LPIPS tăng 0,0152, vượt ngưỡng 0,01 đặt trước**, do mặt đường render ra mịn hơn.

Kết quả thuộc một scene, một seed. Phương pháp vẫn còn yếu ở đầu cảnh (frame 0–3: `right_camera` dịch trái 3 m sai 66,8%, frame 0–1 dịch trái 2 m sai 99,9–100%).

**Hướng tiếp theo**, theo thứ tự:
1. Chạy lại SplatAD và phương pháp đề xuất với seed khác, để biết chênh lệch LPIPS, FID và các số dịch làn có vượt nhiễu không.
2. Đánh giá trên 10 scene PandaSet mà SplatAD dùng (001, 011, 016, 028, 053, 063, 084, 106, 123, 158), báo cáo riêng 9 scene chưa dùng để chọn cấu hình. Đây là điều kiện để kết luận tổng quát. Các scene có hướng dịch làn khác nhau, nên cũng kiểm tra được kết luận về hướng dịch.
3. Cho đầu cảnh: mở rộng khoảng dịch của camera ảo (tới 3 m), hoặc cho camera ảo phạt cả báo gần khi lỗi chỉ do Gaussian dưới mặt đường. Tiêu chí phải đặt trước khi chạy.

---

## Phụ lục A. Siêu tham số

| Thành phần | Giá trị | Cờ trong `splatad_e2.py` |
|---|---|---|
| D | λ 0,1; bật từ bước 1000, tăng tuyến tính tới đủ ở bước 2000; D\* trong 0,5–40 m; ảnh giảm 1/4 độ phân giải | `--e2-depth-loss True --e2-lambda 0.1 --e2-start 1000 --e2-ramp 1000 --e2-dmin 0.5 --e2-dmax 40` |
| Bản đồ độ cao | ô 0,5 m, phân vị 10%, bán kính 40 m quanh quỹ đạo | `--e2-cell 0.5` |
| Ô đường | ≥ 3 phiếu, ≥ 60% phiếu là đường | `--e3-min-votes 3 --e3-road-frac 0.6` |
| I | bỏ điểm khởi tạo sâu hơn 0,5 m dưới mặt đất | `--e2-drop-ug-init True` |
| G | λ dẹt / pháp tuyến 0,1 / 0,1; sàn độ dày 3 mm; dải mặt đường ±0,3 m | `--e3-flat 0.1 --e3-normal 0.1 --e3-floor 0.003 --e3-band 0.3` |
| W | λ 0,1; hai trục lớn ≤ 10 cm; mọi Gaussian trên ô đường có tâm thấp hơn +0,3 m | `--e3-extent 0.1 --e3-extent-max 0.10` |
| V | λ 0,1; dịch ngang ±U(0,5; 2) m mỗi bước; 1/4 độ phân giải; D\* ≤ 30 m; chỉ phạt ED > 1,05·D\* | `--vc 0.1 --vc-min 0.5 --vc-max 2.0 --vc-margin 0.05 --vc-down 4 --vc-every 1 --vc-dmax 30` |

Các thành phần đã loại (O, O′, P, N, S, S′, M, W₀) dùng λ 0,1. Neo: δ Huber 3 cm. Điểm giả: 4 điểm/ô. S: ngưỡng sâu 5 cm. Mã hiện tại không còn các thành phần này; chúng có ở commit `a9781a2`.

## Phụ lục B. Tái tạo kết quả

Toàn bộ quy trình (cài môi trường, tải dữ liệu, mask, huấn luyện, đo, so sánh, hình) chạy bằng `paper_run.py`; xem [server/README.md](../server/README.md). Mã hiện tại giữ D, I, G, W, V (`base`, `r1`, `r13`, mặc định `--e2-dstar-pose viewmat --e2-dstar-offset True --vc-seed 0`); cấu hình đề xuất cũng huấn luyện riêng được bằng [`lanecheck/train.sh`](../lanecheck/train.sh). Toàn bộ số liệu chính của `base`, `r1` và `r13` trong báo cáo được sinh trực tiếp từ quy trình thống nhất này (`server_results/paper_084_r13/` và `server_results/lanecheck/`). Các bảng ablation mở rộng (19 cấu hình với các thành phần đã loại) giữ từ commit `a9781a2`.

Tên cấu hình trong mã và thư mục kết quả:

| Cấu hình | Tên run |
|---|---|
| SplatAD | `base` |
| D+O / D+G+O / D+G+O+P / G+O+P | `e2` / `e2nf` / `e3` / `e3_nd` |
| D+G / D+G+O′ / D+O′ / D+G+O′+M / SplatAD+M | `r1` / `r2` / `r2b` / `r3` / `r4` |
| D+G+P | `r5` |
| D+G+W₀ / D+G+W₀+N / D+G+W+S / D+G+W+S+V | `r6` / `r7` / `r8` / `r9` |
| D+G+W+S+O′ / D+G+W+S′ / D+G+W₀+V / D+G+V | `r10` / `r11` / `r12` / `r14` |
| **Đề xuất (D+G+W+V)** | `r13` |

```bash
python3 ~/splatad_paper/server/paper_run.py run --runs all     # SplatAD, D+G, đề xuất
bash ~/splatad_paper/lanecheck/train.sh r13                     # chỉ huấn luyện phương pháp đề xuất
```

| File kết quả | Nội dung |
|---|---|
| [paper_084_r13/compare/compare.md](../../server_results/paper_084_r13/compare/compare.md), `compare.csv` | Bảng so sánh mới nhất (`base`, `r1`, `r13`) |
| [paper_084_r13/compare/flatness.md](../../server_results/paper_084_r13/compare/flatness.md) | Bề mặt render khi dịch làn 0–3 m (`base`, `r1`, `r13`) |
| [paper_084_r13/compare/nvs_check.md](../../server_results/paper_084_r13/compare/nvs_check.md) | Điểm lidar thật, ảnh theo vùng, trọng số sau mặt đường, lidar render |
| [paper_084_r13/clips/README.md](../../server_results/paper_084_r13/clips/README.md), `per_frame_metrics.csv` | Clip 6 camera và số từng frame |
| [paper_084_r13/run_config.json](../../server_results/paper_084_r13/run_config.json) | Điều kiện huấn luyện + commit mã nguồn |
| [lanecheck/out](../../server_results/lanecheck/out/) | Dịch làn `base`, `r1`, `r13`, tâm Gaussian (`c_r13`) |
| [lanecheck/figs](../../server_results/lanecheck/figs/) | 54 góc nhìn dịch làn: tấm so sánh, dải ảnh theo mức dịch, `index.csv` |
| [_c2w/paper_084/](../../server_results/_c2w/paper_084/compare/compare.md), [_c2w/paper_084_r5/](../../server_results/_c2w/paper_084_r5/compare/flatness.md), [_c2w/lanecheck/](../../server_results/_c2w/lanecheck/) | Kết quả ablation mở rộng (nhóm 1–4, commit `a9781a2`) |
| [phan_tich_03/](phan_tich_03/) | Script phân tích: vùng nhìn (Bảng 25), Gaussian theo dải (Bảng 26), so cặp (Bảng 20, 24); `hinh_bao_cao.py` |

## Tài liệu tham khảo

1. G. Hess *et al.*, "SplatAD: Real-Time Lidar and Camera Rendering with 3D Gaussian Splatting for Autonomous Driving," in *CVPR*, 2025.
2. A. Tonderski *et al.*, "NeuRAD: Neural Rendering for Autonomous Driving," in *CVPR*, 2024.
3. M. Khan, H. Fazlali, *et al.*, "AutoSplat: Constrained Gaussian Splatting for Autonomous Driving Scene Reconstruction," in *ICRA*, 2025. arXiv:2407.02598.
4. H. Zhou *et al.*, "HUGSIM: A Real-Time, Photo-Realistic and Closed-Loop Simulator for Autonomous Driving," arXiv:2412.01718, 2024.
5. K. Xia, J. Jia, K. Jin, Y. Bai, L. Sun, D. Tao, Y. Zhang, "D²GS: Dense Depth Regularization for LiDAR-free Urban Scene Reconstruction," in *NeurIPS*, 2025. arXiv:2510.25173.
6. "DHGS: Decoupled Hybrid Gaussian Splatting for Driving Scene," arXiv:2407.16600, 2024.
7. "TCLC-GS: Tightly Coupled LiDAR-Camera Gaussian Splatting for Autonomous Driving," in *ECCV*, 2024. arXiv:2404.02410.
8. K. Tan, Y. Shen, H. Zhu, *et al.*, "ExtraGS: Geometric-Aware Trajectory Extrapolation with Uncertainty-Guided Generative Priors," arXiv:2508.15529, 2025.
9. RoGS, arXiv:2405.14342.
10. D. Chen *et al.*, "PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction," *IEEE TVCG*, 2024. arXiv:2406.06521.
11. E. Xie *et al.*, "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers," in *NeurIPS*, 2021.
