# Ghi chú Related Work: 6 bài chính, đã đọc lại từ bản gốc

Đọc ngày 02/12/2026 từ bản HTML trên arXiv (PDF của HUGSIM và D²GS quá lớn, không tải được). Mọi công thức và con số dưới đây đều đọc **nguyên văn** từ bài. Chỗ nào là suy luận, hoặc bài không nêu, đều có ghi chú rõ.

Mục đích: làm nguồn cho slide Related Work. Chỉ đưa lên slide những gì có trong ghi chú này.

---

## Tóm tắt một dòng

| Bài | Nơi đăng | Code | Dữ liệu | Sửa gì | Có giám sát độ sâu camera? | Ràng buộc mặt đường |
|---|---|---|---|---|---|---|
| AutoSplat | ICRA 2025 (theo trang dự án) | Không | **PandaSet**, KITTI | Đường và trời méo khi dịch làn | Không | Phạt roll, pitch, độ dày theo trục z (β = 1000) |
| HUGSIM | IEEE TPAMI vol. 48(4), 2026 (DOI 10.1109/TPAMI.2025.3647952), bản mở rộng tạp chí của HUGS (CVPR 2024) | Có (hyzhou404/HUGSIM) | KITTI-360, Waymo, nuScenes, PandaSet | Mặt đất sai hình học, ảnh ngoại suy méo | Không (chỉ dùng RGB) | Nhiều mặt phẳng cục bộ, phạt phương sai độ cao, khoá cứng hướng xoay |
| D²GS | NeurIPS 2025 | Có (Les1a/D2GS) | Waymo | Dựng cảnh không cần lidar | Có: độ sâu dày từ mô hình đơn ảnh (Marigold) | Road Node: kéo về một độ cao chung + pháp tuyến hướng lên + dẹt |
| DHGS | arXiv 2024 (không ghi nơi đăng) | Không | Waymo | Vùng gần xe xấu khi đổi góc nhìn | Không | Mô hình đường riêng, SDF học từ lidar |
| TCLC-GS | ECCV 2024 | Không (chỉ có video demo) | Waymo, nuScenes | Dùng lidar chưa hết, độ sâu thưa | Có: độ sâu dày render từ mesh lidar, **mọi pixel** | Không có loss riêng cho đường |
| PGSR | TVCG 2024 | Có (zju3dv/pgsr) | MipNeRF360, DTU, TnT (**không phải cảnh lái xe**) | Độ sâu và bề mặt của 3DGS không chính xác | Không (dùng nhất quán đa view) | Không riêng cho đường; dẹt mọi Gaussian |
| ExtraGS | arXiv 2025 (không ghi nơi đăng) | Không (chỉ có trang dự án) | Waymo, nuScenes | Ảnh méo khi dịch ngang quỹ đạo 3 m (đường và vật ở xa) | Không | Gaussian đường đặt cố định trên bản đồ độ cao H(x,y) do MLP học từ ảnh; giả định đường phẳng cục bộ, có độ dốc |

---

## 1. AutoSplat (arXiv 2407.02598)

- **Vấn đề:** Gaussian của đường và trời không có ràng buộc hình học, nên sinh vật thể lơ lửng. Khi dịch camera sang ngang, mặt đường méo và vạch kẻ đường biến mất.
- **Xác định Gaussian đường:**
  - Khởi tạo từ lidar gộp nhiều lần quét.
  - Chiếu điểm lidar lên mask Mask2Former để gán mỗi Gaussian vào một trong ba lớp: đường, trời, khác.
  - Trong lúc train nền, vị trí của Gaussian đường và trời được giữ cố định.
- **Loss (Eq. 4–5):**
  - `L_BG = (1−λ)L1 + λ·L_DSSIM + β·C_g`
  - `C_g = (1/N_g) Σ (|φ_i| + |θ_i| + |s_z,i|)`, áp cho mọi Gaussian thuộc lớp đường hoặc trời.
  - φ, θ là góc roll và pitch; s_z là độ dày theo trục z. β = 1000. Đây là ràng buộc mềm.
- **Không có loss độ sâu.** Lidar chỉ dùng để khởi tạo và gán lớp.
- **Ablation:** bỏ ràng buộc thì FID tệ hơn 4,8 điểm (dịch 1 m) đến 18,9 điểm (dịch 3 m). Số chi tiết theo từng mức dịch chỉ có trong hình.
- **So với mình:** cùng PandaSet và cùng mục tiêu dịch làn. Khác ở hai điểm:
  - Pháp tuyến bị ép về **phương thẳng đứng toàn cục**; mình dùng pháp tuyến cục bộ lấy từ bản đồ độ cao.
  - AutoSplat **không giám sát độ sâu** của camera.

## 2. HUGSIM (arXiv 2412.01718)

- **Vấn đề:** xây bộ mô phỏng lái xe vòng kín bằng 3DGS. Gaussian mặt đất sai hình học làm vạch kẻ đường méo ở góc nhìn ngoại suy (chú thích Hình 3).
- **Mô hình mặt đất:**
  - Giả định mặt đất chỉ phẳng trong một khoảng ΔZ. Mỗi mặt phẳng cục bộ có độ cao cố định so với camera gần nhất, và các mặt phẳng chồng lên nhau.
  - Gaussian mặt đất **bị khoá** độ dày s_y và hướng xoay q, để luôn dẹt và hướng lên. Vị trí, độ rộng s_x, s_z, độ đục và màu vẫn được học.
  - **Có bám dốc gần đúng** (kiểm lại 06/12/2026): bài viết nguyên văn "Since the camera poses reflect the surface slopes, this multi-plane approach effectively models such complex scenarios". Tức là dốc được xấp xỉ từng đoạn theo tư thế camera, không phải một phương thẳng đứng toàn cục. Không được nói HUGSIM "không theo được dốc"; nói đúng là "chỉ xấp xỉ dốc theo tư thế camera, không bám bề mặt đo được".
- **Loss (Eq. 14):**
  - `L_ground = 1/(N−1) Σ_{z_i − z_0 < Δz} (μ_y,i^cam − μ̄_y^cam)²`, tức phương sai độ cao trong một mảnh.
  - Bài **không nêu** trọng số và giá trị Δz.
- **Không có giám sát độ sâu** (bài nói giám sát độ sâu render "không giải quyết được" vấn đề) **và không có loss pháp tuyến**. Lidar chỉ dùng để đánh giá.
- **Ablation (Bảng IX):** đo PSNR, SSIM, LPIPS ở góc nội suy và KID ở góc ngoại suy. Dữ liệu nhiều khả năng là 4 chuỗi nuScenes: bảng không ghi, nhưng hàng "Ours" trùng với Bảng VI, mà Bảng VI ghi rõ 4 chuỗi nuScenes.

  | | PSNR | SSIM | LPIPS | KID ngoại suy |
  |---|---|---|---|---|
  | Bỏ L_ground | **28,03** | **0,928** | **0,059** | 0,249 |
  | Đầy đủ | 27,44 | 0,924 | 0,061 | **0,196** |

  Chú thích bảng: bỏ L_ground thì chỉ số ở góc nội suy **tốt hơn**, nhưng ảnh ngoại suy có vết lỗi rõ.
- **Cách nói đúng:** "chỉ số ảnh ở góc nội suy không phản ánh lỗi hình học mặt đất". Đây là ý của chú thích bảng, bài không viết thành một câu kết luận riêng.
- **So với mình:** HUGSIM ép phẳng bằng cách **khoá cứng** hướng xoay; mình dùng loss mềm. HUGSIM không dùng độ sâu.

## 3. D²GS (arXiv 2510.25173, NeurIPS 2025)

- **Vấn đề:** dựng cảnh đô thị **không cần lidar**. Lý do tác giả đưa ra: lidar cần hiệu chỉnh thời gian và không gian với camera, gây sai số chiếu, lại đắt và chỉ cho độ sâu thưa.
- **Khởi tạo:** độ sâu đa view từ DepthSplat được chiếu ngược thành khoảng 100 triệu điểm, rồi tỉa theo độ đục còn khoảng 2 triệu.
- **Depth Enhancer:**
  - Dùng Marigold (mô hình khuếch tán, theo cách làm của Marigold-DC), lấy độ sâu render làm "gợi ý" để tinh chỉnh, cứ N = 20 bước một lần.
  - Chỉ giữ pixel tin cậy (Eq. 1): `max(D_cur/D_prev, D_prev/D_cur) < λ_C`, với λ_C = 2.
  - `L_depth` so độ sâu render với độ sâu tham chiếu dày, nhưng bài **không cho công thức và không cho trọng số λ_depth**.
- **Road Node (Eq. 6–7):**
  - Gaussian đường được chọn bằng mask đường; bài không nêu mô hình phân đoạn.
  - `L_plane = mean (μ_z,i − μ̄_z)²`. Ở đây μ̄_z là **độ cao trung bình của các điểm đường lúc khởi tạo**, tức một độ cao chung cho cả đường.
  - `L_shape = mean(λ_normal‖n_i − ẑ‖₂ + λ_flat‖s_min,i‖₁)`. n_i là trục có độ dài nhỏ nhất; ẑ là "the normal of the ground", tức pháp tuyến của **một mặt phẳng đất tính trước** (bài không nói rõ có phải trục thẳng đứng toàn cục hay không; kiểm lại 06/12/2026).
  - D²GS **có** ràng buộc riêng cho đường (Road Node), nên không được gộp với TCLC-GS vào câu "không có ràng buộc riêng cho mặt đường".
  - `L_road = L_plane + L_shape`.
  - Trọng số (Bảng 4): **λ_road = 0,1**, λ_normal = 10, λ_flat = 1.
- **Ablation:**
  - Bỏ Road Node (12 chuỗi Waymo): AbsRel tăng từ 0,1303 lên 0,1535.
  - Bảng 9 (8 chuỗi): bỏ L_plane thì AbsRel 0,1395; bỏ L_shape thì 0,1211; đầy đủ 0,1161.
- **So với mình:**
  - Trọng số 0,1 của mình lấy theo λ_road của bài này.
  - Khác 1: D²GS kéo cả đường về **một độ cao và phương thẳng đứng chung**; mình dùng bản đồ độ cao và pháp tuyến cục bộ (đường dốc vẫn đúng).
  - Khác 2: độ sâu của D²GS đến từ mô hình đơn ảnh; của mình đến từ lidar.

## 4. DHGS (arXiv 2407.16600)

- **Vấn đề:** chất lượng vùng gần xe dễ vỡ khi đổi góc nhìn; 3DGS thiếu ràng buộc hình học nên có lỗ và vết lỗi ở góc nhìn mới.
- **Cách làm:**
  - Tách cảnh thành **mô hình đường gần xe** và **mô hình môi trường**, mỗi phần là một mô hình Gaussian riêng. Đường được xác định bằng mask Mask2Former, điểm khởi tạo lấy từ lidar.
  - Dùng Scaffold-GS và 2DGS làm nền. Bản tóm tắt cho rằng đường dùng 2DGS, nhưng chưa đọc được nguyên văn.
- **SDF mặt đường:**
  - Một MLP được train trước trên điểm lidar của đường (loss khoảng cách, pháp tuyến, eikonal), rồi giữ cố định.
  - Loss lên Gaussian đường (Eq. 16): `L_sdf = mean(λ_d|f(x_i)| + λ_n sin²⟨∇f(x_i), t_n⟩)`, với λ_d = λ_n = 0,1 và λ_sdf = 1. Nghĩa là kéo tâm Gaussian về bề mặt và xoay pháp tuyến theo gradient của SDF.
- **Ghép hai mô hình:** theo thứ tự độ sâu (Eq. 9–13), kèm loss truyền qua (transmittance), loss nhất quán độ sâu ở biên và loss TV.
- **Không có giám sát độ sâu camera.** Đánh giá: Waymo 32 cảnh tĩnh, PSNR, SSIM, LPIPS và FID ở góc nhìn tự do. **Không báo chỉ số độ sâu.**
- **So với mình:** gần mình nhất ở chỗ cũng dùng **bề mặt dựng từ lidar** để kéo Gaussian đường về đúng chỗ, với pháp tuyến cục bộ. Khác ở hai điểm:
  - DHGS phải tách hai mô hình và sửa cả bước ghép ảnh; mình giữ nguyên SplatAD và dùng bản đồ độ cao thay cho MLP SDF.
  - DHGS ràng buộc **vị trí Gaussian**; mình ràng buộc **độ sâu render theo tia camera**.

## 5. TCLC-GS (arXiv 2404.02410, ECCV 2024)

- **Vấn đề:** các phương pháp trước chỉ dùng lidar để khởi tạo, chưa khai thác hết; độ sâu lidar thì thưa.
- **Cách làm:**
  - Gộp các lần quét lidar theo quỹ đạo, học SDF và màu trên octree.
  - Dùng marching cubes ra mesh có màu, rồi khởi tạo Gaussian trên mesh.
  - Ray-trace mesh để ra **độ sâu dày** cho mọi ảnh.
- **Loss (Eq. 11):** `(1−λ_ssim)L1 + λ_ssim L_ssim + λ_depth·L1(D, D̂) + λ_smooth L_smooth + λ_sky L_sky`.
  - Độ sâu dạng **nghịch đảo**, áp cho **toàn ảnh**, không riêng đường.
  - Bài không cho giá trị λ.
- **Kết quả (Waymo):** AbsRel 0,03 (3DGS: 0,42); PSNR 28,11 (3DGS: 26,36).
- **Ablation:** dòng "w/o dense depth supervision" thực chất là **bỏ toàn bộ giám sát độ sâu** (chỉ train bằng RGB): AbsRel 0,37. Vì vậy không tách được lợi ích riêng của độ sâu *dày* so với lidar thưa.
- **So với mình:** ý tưởng giống D\* nhất: biến hình học lidar thành độ sâu dày cho camera. Khác ở ba điểm:
  - Mình dùng bản đồ độ cao thay cho mesh SDF, nhẹ hơn nhiều.
  - Mình chỉ áp cho pixel đường.
  - Mình cắt tia camera với bề mặt bằng phép giải tích, không cần ray-tracing mesh.

## 6. PGSR (arXiv 2406.06521, TVCG 2024)

- **Vấn đề:** độ sâu của 3DGS `D = Σ T_i α_i z_i` ứng với một mặt cong, lệch khỏi bề mặt thật, và bị kéo về phía camera khi tổng trọng số < 1.
- **Làm dẹt (Eq. 1):** `L_s = ‖min(s1, s2, s3)‖₁`, trọng số λ1 = 100. Giá trị 100 lấy từ phần tóm tắt, chưa đọc được nguyên văn.
- **Pháp tuyến:** là hướng của trục có độ dài nhỏ nhất, **lật về phía camera** (góc với hướng nhìn > 90°). Được trộn theo alpha thành bản đồ pháp tuyến N (Eq. 2).
- **Độ sâu không lệch:**
  - Trộn khoảng cách tới mặt phẳng `d_i = (R_cᵀ(μ_i − T_c))ᵀ(R_cᵀ n_i)` thành bản đồ 𝒟 (Eq. 3).
  - Giao tia với mặt phẳng: `D(p) = 𝒟 / (N(p) K⁻¹ p̃)` (Eq. 4).
- **Loss khác:** nhất quán độ sâu–pháp tuyến một view (λ2 = 0,015), nhất quán màu và hình học đa view, bù phơi sáng. Các trọng số λ lấy từ phần tóm tắt.
- **Dữ liệu:** MipNeRF360, DTU, Tanks and Temples. **Không phải cảnh lái xe.**
- **So với mình:** mình lấy hai điểm từ PGSR:
  - Pháp tuyến là trục ngắn nhất (trong loss pháp tuyến).
  - Pháp tuyến lật về phía camera, trộn theo trọng số (trong chỉ số θ).

  Mình **không** dùng độ sâu không lệch và các loss đa view của PGSR.

## 7. ExtraGS (arXiv 2508.15529)

Đọc ngày 03/12/2026 từ bản HTML v2. Tác giả: K. Tan, Y. Shen, H. Zhu, *et al.* (Xiaomi EV). Bài không ghi nơi đăng; không có link code, chỉ có trang dự án.

- **Vấn đề:** render góc nhìn dịch ngang khỏi quỹ đạo ghi hình (kiểu đổi làn). Bài nêu hai chỗ hỏng: mặt đường (góc nhìn gần song song, ít vân) và vật ở xa.
- **Road Surface Gaussians (RSG):**
  - Mặt đường là một SDF giảm chiều (Eq. 1–2): `d(p) = |cosθ|(p_z − H(p_x, p_y))`. Độ cao H và độ dốc do MLP dự đoán từ hash grid theo (x, y).
  - Giả định nguyên văn: đường **phẳng cục bộ**, độ cao thay đổi trơn trên toàn cục. Độ dốc là một số vô hướng do MLP xuất ra, không phải véc-tơ pháp tuyến.
  - Gaussian đường có 2 chiều kích thước, đặt tại `(μ_x, μ_y, H(μ_x, μ_y))`. Vị trí được tính lại không qua gradient ở mỗi vòng lặp; **chỉ màu được tối ưu**.
  - SDF chỉ dùng lúc train. Lúc test chỉ render Gaussian.
  - Gaussian đường được chọn bằng mask phân đoạn có sẵn. Bài **không nói** dùng lidar để dựng mặt đường: mặt đường được học từ ảnh qua `L_sdf`.
- **Loss:**
  - `L_sdf = ‖P̂ − P‖₁ + Σ(‖∇d‖₂ − 1)²` (Eq. 3), với P là các pixel trong mask đường; bài không định nghĩa P̂.
  - Ngoài ra có loss mask, loss bất định (NLL) và loss ảnh.
  - Trọng số λ_sdf = 0,5, λ_mask = 0,5 (6 giá trị cho 7 ký hiệu, nên λ_ex không rõ).
- **Không có loss độ sâu.** Lidar chỉ được nhắc khi nói vật ở xa không có lidar.
- **Thành phần khác:**
  - Từ vòng lặp 30.000, bài tạo ảnh giả ở góc dịch 1,5 m rồi 3 m bằng mô hình sinh (MagicDriveV2 hoặc Difix3D), có trọng số theo độ bất định.
  - Có thêm Gaussian xa với hệ số co giãn học được, và mã hoá màu giả.
  - Theo OmniRe cho xử lý dữ liệu và scene graph.
- **Ablation mặt đường (Bảng 3, không dùng mô hình sinh):**

  | | PSNR vùng đường | SSIM vùng đường | FID dịch 3 m |
  |---|---|---|---|
  | 3DGS | **29,22** | **0,862** | 90,67 |
  | 2DGS (khởi tạo lidar) | 24,67 | 0,758 | 75,51 |
  | SDF (StreetSurf) | 27,81 | 0,741 | 77,08 |
  | RSG | 27,92 | 0,812 | **67,72** |

  Bảng 4: bỏ RSG thì FID sau ảnh giả tăng từ 81,03 lên 84,74.
- **Đánh giá:** chỉ có chỉ số ảnh (PSNR/SSIM vùng đường, FID ở 3 m, IoU phát hiện vật và làn đường). **Không có chỉ số độ sâu hay hình học mặt đường.**
- **So với mình:**
  - **Rất gần về biểu diễn:** cũng dùng bản đồ độ cao H(x, y) có độ dốc cục bộ để đặt Gaussian đường. Nếu bị hỏi, đây là bài giống ý tưởng của mình nhất.
  - Khác 1: H của ExtraGS **học từ ảnh**, không có độ sâu; H của mình **dựng từ lidar**, rồi dùng để giám sát độ sâu render theo tia camera.
  - Khác 2: ExtraGS khoá cứng vị trí Gaussian lên mặt H; mình dùng loss mềm, giữ nguyên SplatAD.
  - Khác 3: ExtraGS sửa góc dịch làn bằng ảnh giả từ mô hình sinh; mình không dùng mô hình sinh (đây cũng là một hướng cho hạn chế dịch làn xa).
  - Khác 4: ExtraGS chỉ đo bằng chỉ số ảnh; mình đo trực tiếp hình học.

---

## Rà lại các bài trong danh sách đã loại (đọc ngày 03/12/2026)

Trước đây các bài này bị loại chỉ dựa trên tóm tắt. Lần này đã đọc toàn văn bản HTML trên arXiv (riêng GS-Occ3D chỉ đọc tóm tắt). **Kết luận: ReconDreamer++ bị loại sai và phải đưa vào.** RoGS và DeSiRe-GS nên nhắc ngắn. Ba bài còn lại loại là đúng.

## 8. ReconDreamer++ (arXiv 2503.18438, ICCV 2025): **phải đưa vào**

- **Code:** GigaAI-research/ReconDreamer-Plus.
- **Dữ liệu:** Waymo 8 cảnh, nuScenes 8 cảnh, **PandaSet 10 cảnh**, EUVS 4 cảnh.
- **Vấn đề:** dựng cảnh lái xe theo từng cảnh (dòng Street Gaussians) cho **quỹ đạo mới (dịch làn)**, tập trung vào chất lượng mặt đất.
- **Mô hình mặt đất:**
  - Cảnh tách thành mặt đất, nền tĩnh và vật động.
  - Mặt đất là một tập Gaussian **khởi tạo từ điểm lidar đã phân đoạn là đường**.
  - Trong lúc train, **vị trí Gaussian mặt đất bị giữ cố định**, chỉ các tham số khác được tối ưu.
  - Không có loss độ cao, loss dẹt hay loss pháp tuyến.
- **Giám sát độ sâu ở góc nhìn mới:**
  - Gộp điểm lidar tĩnh nhiều khung, chiếu vào camera ở quỹ đạo mới: `D_novel = Proj(Pts_fuse, C_novel) ⊙ (1 − M_novel)`, bỏ vùng vật động.
  - Loss tổng `λ1 L_RGB + λ2 L_SSIM + λ3 L_Depth`; bài không định nghĩa L_Depth chi tiết.
  - Ảnh ở góc nhìn mới do mô hình sinh (DriveRestorer) phục hồi.
- **Ablation loss độ sâu (Bảng 5, Waymo, dịch 3 m):**
  - Không có loss độ sâu: NTA 0,539, NTL 54,58, FID 93,56.
  - Có loss độ sâu: NTA 0,561, NTL 55,91, FID 77,51.
- **Đánh giá:**
  - PSNR, SSIM, LPIPS trên quỹ đạo gốc.
  - NTA-IoU, NTL-IoU (IoU làn đường trong ảnh) và FID ở quỹ đạo mới.
  - **Không có chỉ số độ sâu hay hình học mặt đường.**
- **So với mình:** đây là **bài gần nhất về bối cảnh**: theo từng cảnh, dùng lidar cho mặt đất, giám sát độ sâu từ lidar, đo dịch làn, có PandaSet. Khác ở bốn điểm:
  - Độ sâu của họ là điểm lidar gộp chiếu vào ảnh, nên vẫn thưa ở xa và phụ thuộc mật độ điểm. D\* của mình là giao tia với bản đồ độ cao, nên **dày trên mọi pixel đường**.
  - Họ khoá vị trí Gaussian mặt đất vào điểm lidar; mình dùng loss mềm với pháp tuyến cục bộ.
  - Họ dùng mô hình sinh để sửa ảnh góc nhìn mới; mình không.
  - Họ chỉ đo bằng chỉ số ảnh và phát hiện làn; mình đo hình học.
- **Ảnh hưởng tới các chương khác:**
  - Hướng phát triển "giám sát độ sâu ở camera ảo" (docs/15) **đã được ReconDreamer++ làm** bằng lidar gộp. Khi trình bày phải trích bài này. Điểm mới của mình nằm ở chỗ dùng D\* dày thay cho lidar chiếu.
  - Câu hỏi dễ gặp: "Sao không so với ReconDreamer++? Bài có code và có PandaSet." Cần chuẩn bị câu trả lời.

## 9. RoGS (arXiv 2405.14342): nên nhắc ngắn

- **Bài toán:** **chỉ dựng mặt đường** để lập bản đồ: ảnh RGB, nhãn phân đoạn và độ cao nhìn từ trên xuống (BEV). Không dựng cả cảnh, không render ảnh camera.
- **Biểu diễn:**
  - Surfel 2D đặt tại đỉnh một lưới đều quanh quỹ đạo xe. Mỗi đỉnh có **độ cao z học được**, thực chất là một bản đồ độ cao.
  - Khởi tạo z và hướng xoay theo tư thế xe.
- **Lidar:** loss độ cao `L_z = Σ‖z_i − z̄_i‖²`, với z̄ là độ cao của điểm lidar gần nhất trên mặt phẳng xy. Loss trơn `L_smooth` giữa các đỉnh lân cận.
- **Dữ liệu và chỉ số:** nuScenes, KITTI; đo sai số độ cao (RMSE). Có lidar thì sai số độ cao trung bình giảm từ 0,154 xuống 0,094.
- **So với mình:**
  - Gần về ý tưởng bản đồ độ cao từ lidar.
  - Nhưng RoGS chỉ dựng mặt đường dưới dạng bản đồ, không có độ sâu camera và không có loss pháp tuyến.
  - Lidar ở RoGS so độ cao từng đỉnh với điểm gần nhất. Mình cắt tia camera với bản đồ độ cao.

## 10. DeSiRe-GS (arXiv 2411.11921, CVPR 2025): nên nhắc ngắn (thay vai trò của PGSR)

- **Code:** chengweialan/DeSiRe-GS.
- **Bài toán:** tách tĩnh–động tự giám sát và dựng bề mặt cho cảnh lái xe; dữ liệu Waymo, KITTI.
- **Ràng buộc hình học:**
  - Làm dẹt: `L_s = ‖min(s1, s2, s3)‖`.
  - **Pháp tuyến:** `n = R·argmin(s)`, tức trục ngắn nhất, **giống cách mình định nghĩa**.
  - Loss pháp tuyến so với pháp tuyến đơn ảnh (Omnidata), nhất quán đa view, phạt Gaussian quá to.
  - **Không có gì riêng cho mặt đường.**
- **Độ sâu:** độ sâu lidar **thưa** chiếu vào ảnh, L1. Bài tự nhận lidar thưa nên giám sát "chưa đầy đủ".
- **Đánh giá:** PSNR và độ sâu L1 so với lidar toàn ảnh. Không đo riêng mặt đường.
- **So với mình:** là bài **lái xe** dùng đúng định nghĩa pháp tuyến "trục ngắn nhất", nên có thể trích cạnh PGSR. Khác ở chỗ áp cho mọi Gaussian, dùng lidar thưa, và không có ràng buộc hay phép đo riêng cho đường.

## 11. Ba bài loại là đúng

- **DriveSplat (arXiv 2508.15376):**
  - Độ sâu đơn ảnh tương đối (Depth Anything V2, loss tương quan, bất biến tỉ lệ) và pháp tuyến đơn ảnh, áp toàn ảnh.
  - Không có cơ chế nào cho mặt đường; lidar chỉ dùng khởi tạo.
  - Cùng hướng với D²GS nhưng không riêng cho đường. Nếu cần, chỉ nhắc một dòng ở hướng độ sâu dày.
- **RoadVGGT (arXiv 2607.23758):**
  - Dựng mặt đường **feed-forward** (không tối ưu theo từng cảnh) bằng backbone OmniVGGT.
  - Đo Z-RMSE độ cao; không có dịch làn.
  - Khác mô hình bài toán.
- **GS-Occ3D (arXiv 2507.19451, ICCV 2025):**
  - Dựng occupancy chỉ từ camera để tự gán nhãn.
  - Có dựng mặt đất, nhưng mục tiêu là nhãn occupancy, không phải render góc nhìn mới.
  - Chỉ đọc tóm tắt.

---

## Điểm khác của phương pháp đề xuất (rút từ 6 bài trên)

1. **Giám sát độ sâu dày từ lidar, chỉ cho mặt đường, bằng giao tia–bản đồ độ cao.** TCLC-GS cũng dùng lidar nhưng phải dựng mesh và áp cho toàn ảnh. D²GS thì dùng độ sâu đơn ảnh. AutoSplat, HUGSIM và DHGS không giám sát độ sâu camera.
2. **Pháp tuyến cục bộ lấy từ bản đồ độ cao.** AutoSplat, HUGSIM và D²GS đều ép về phương thẳng đứng chung; D²GS còn kéo cả đường về một độ cao. DHGS có pháp tuyến cục bộ nhưng phải học thêm một MLP SDF và tách mô hình. ExtraGS cũng dùng bản đồ độ cao có độ dốc, nhưng học từ ảnh (không lidar, không độ sâu) và khoá cứng vị trí Gaussian lên mặt đó.
3. **Loại bỏ điểm khởi tạo ngẫu nhiên nằm dưới mặt đất.** Đây là nguyên nhân riêng của SplatAD, không bài nào trong 6 bài đề cập.
4. **Đo trực tiếp hình học mặt đường** (Bad₁₅ theo khoảng cách, R, θ):
   - AutoSplat, HUGSIM và DHGS chỉ đo FID/KID ở góc ngoại suy; ExtraGS đo thêm PSNR/SSIM trên vùng đường, vẫn là chỉ số ảnh.
   - TCLC-GS và D²GS đo AbsRel trên toàn ảnh so với lidar thưa.
5. **Giữ nguyên kiến trúc SplatAD**, bao gồm cả nhánh render lidar. Mọi thay đổi chỉ nằm ở lúc train.

## Chỗ docs/02 cần sửa hoặc nói chính xác hơn

- **HUGSIM:**
  - Nên nói "chỉ số ảnh ở góc nội suy không phản ánh lỗi mặt đất (chú thích Bảng IX)", không nói như thể đó là câu kết luận của bài.
  - Dữ liệu ablation là 4 chuỗi nuScenes theo suy luận (bảng không ghi).
  - HUGSIM khoá cứng hướng xoay chứ không dùng loss pháp tuyến.
- **D²GS:** L_plane kéo về **một độ cao chung** (μ̄_z), không phải mặt phẳng cục bộ.
- **TCLC-GS:** độ sâu dày áp cho toàn ảnh, không riêng đường.
- **AutoSplat:** docs/02 viết đúng; ghi thêm là không có loss độ sâu.
