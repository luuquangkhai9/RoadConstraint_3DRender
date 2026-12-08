# Các nghiên cứu liên quan

*Viết theo văn phong mục Related Work của bài báo khoa học. Nguồn: `docs/12_ghi_chu_related_work_da_kiem_tra.md`; mọi số liệu đã đối chiếu với bản gốc. Không nhắc tới các bài nền.*

---

**Ràng buộc hình học cho Gaussian mặt đường.** Trong tái dựng cảnh lái xe bằng Gaussian Splatting, mặt đường là vùng dễ sai hình học nhất. Nhựa đường ít vân, và camera chủ yếu nhìn dọc theo hướng xe chạy, nên loss ảnh không đủ để xác định vị trí của các Gaussian trên đường. Một số công trình giải quyết vấn đề này bằng cách thêm ràng buộc hình dạng cho các Gaussian thuộc mặt đường.

AutoSplat [1] xác định Gaussian mặt đường bằng cách chiếu điểm lidar lên mặt nạ phân đoạn, rồi phạt góc roll, góc pitch và độ dày theo phương thẳng đứng của chúng. Ràng buộc này làm giảm FID ở các góc nhìn dịch làn từ 4,8 điểm (dịch 1 m) đến 18,9 điểm (dịch 3 m).

HUGSIM [2] biểu diễn mặt đất bằng nhiều mặt phẳng cục bộ. Hướng xoay và độ dày của Gaussian mặt đất bị cố định, còn độ cao của chúng trong từng mảnh nhỏ bị phạt theo phương sai. Đáng chú ý, ablation của HUGSIM cho thấy khi bỏ ràng buộc này, các chỉ số ảnh ở góc nhìn nội suy còn tốt hơn, trong khi ảnh ở góc nhìn ngoại suy xuất hiện nhiều lỗi. Nói cách khác, các chỉ số ảnh thông thường không phản ánh được sai số hình học của mặt đất.

D²GS [3] đề xuất Road Node: kéo các Gaussian mặt đường về độ cao trung bình của mặt đường, đồng thời buộc chúng dẹt và có pháp tuyến trùng phương thẳng đứng.

Ba phương pháp trên đều giả định toàn bộ mặt đường có chung một hướng pháp tuyến, nên không mô tả được độ dốc cục bộ của đường. DHGS [4] khắc phục điểm này bằng một trường khoảng cách có dấu (SDF) học từ điểm lidar mặt đường. SDF này kéo tâm Gaussian về bề mặt và căn pháp tuyến của Gaussian theo gradient của nó. Đổi lại, cảnh phải được tách thành hai mô hình Gaussian riêng biệt, ghép với nhau theo thứ tự độ sâu khi render.

ExtraGS [6] nhắm vào bài toán dịch quỹ đạo sang ngang. Mặt đường được biểu diễn bằng một bản đồ độ cao có độ dốc cục bộ, do MLP học từ ảnh, và các Gaussian đường được đặt cố định lên bề mặt này, chỉ còn màu được tối ưu. Để cải thiện ảnh ở góc nhìn dịch làn, phương pháp bổ sung ảnh giả sinh bởi mô hình khuếch tán trong quá trình huấn luyện. Bề mặt đường của ExtraGS không dùng lidar hay độ sâu nào, và được đánh giá hoàn toàn bằng chỉ số ảnh.

Điểm chung của nhóm phương pháp này là chỉ ràng buộc vị trí và hình dạng của từng Gaussian. Chúng không kiểm tra trực tiếp độ sâu render dọc theo tia camera, trong khi chính đại lượng này quyết định ảnh ở góc nhìn mới.

**Giám sát độ sâu dày.** Lidar chỉ cung cấp độ sâu thưa và gần như không phủ phần mặt đường sát xe. Một hướng khác vì vậy tạo độ sâu dày để giám sát camera.

TCLC-GS [5] gộp các lần quét lidar và học một SDF trên cấu trúc octree. Từ SDF này, phương pháp trích ra mesh bằng marching cubes, rồi ray-trace mesh để có bản đồ độ sâu dày cho mọi ảnh huấn luyện. Trên Waymo, giám sát này giảm AbsRel từ 0,42 (3DGS) xuống 0,03.

D²GS [3] hướng tới bối cảnh không có lidar. Độ sâu được khởi tạo từ một mô hình ước lượng đa view, sau đó được một mô hình khuếch tán tinh chỉnh dần trong quá trình huấn luyện. Chỉ những pixel có độ sâu ổn định giữa hai lần cập nhật mới được dùng để giám sát.

Cả hai phương pháp đều áp dụng giám sát trên toàn ảnh và báo cáo sai số độ sâu trung bình so với điểm lidar thưa. Vì vậy, kết quả của chúng chưa cho biết độ chính xác riêng của mặt đường ở vùng gần xe.

**Định vị nghiên cứu.** Khác với các công trình trên, chúng tôi kết hợp cả hai hướng trong SplatAD, chỉ áp dụng cho mặt đường và giữ nguyên kiến trúc cũng như cách render của mô hình gốc:
- Thứ nhất, độ sâu tham chiếu dày cho pixel đường được tính bằng cách cắt tia camera với bản đồ độ cao dựng từ lidar, không cần dựng mesh. Khác với ExtraGS, bản đồ độ cao này lấy từ đo đạc lidar chứ không học từ ảnh, và được dùng để giám sát độ sâu render chứ không chỉ để đặt vị trí Gaussian.
- Thứ hai, loss độ dẹt và loss pháp tuyến dùng pháp tuyến cục bộ lấy từ độ dốc của bản đồ độ cao, nên mặt đường theo được độ dốc mà không phải tách cảnh thành nhiều mô hình hay khoá cứng Gaussian lên một bề mặt cố định.
- Thứ ba, chúng tôi loại bỏ các điểm khởi tạo ngẫu nhiên nằm dưới mặt đất, một nguyên nhân gây lỗi rò độ sâu đặc thù của SplatAD.

Cuối cùng, thay vì chỉ dựa vào các chỉ số ảnh, chúng tôi đánh giá trực tiếp hình học mặt đường: tỉ lệ pixel sai độ sâu theo khoảng cách, độ gồ ghề và độ lệch pháp tuyến của bề mặt render.

---

## Tài liệu tham khảo

[1] M. Khan, H. Fazlali, *et al.*, "AutoSplat: Constrained Gaussian Splatting for Autonomous Driving Scene Reconstruction," in *Proc. IEEE ICRA*, 2025. arXiv:2407.02598.

[2] H. Zhou, *et al.*, "HUGSIM: A Real-Time, Photo-Realistic and Closed-Loop Simulator for Autonomous Driving," arXiv:2412.01718, 2024.

[3] K. Xia, J. Jia, K. Jin, Y. Bai, L. Sun, D. Tao, Y. Zhang, "D²GS: Dense Depth Regularization for LiDAR-free Urban Scene Reconstruction," in *NeurIPS*, 2025. arXiv:2510.25173.

[4] "DHGS: Decoupled Hybrid Gaussian Splatting for Driving Scene," arXiv:2407.16600, 2024. *(cần bổ sung tên tác giả từ trang arXiv)*

[5] "TCLC-GS: Tightly Coupled LiDAR-Camera Gaussian Splatting for Autonomous Driving," in *ECCV*, 2024. arXiv:2404.02410. *(cần bổ sung tên tác giả từ trang arXiv)*

[6] K. Tan, Y. Shen, H. Zhu, *et al.*, "ExtraGS: Geometric-Aware Trajectory Extrapolation with Uncertainty-Guided Generative Priors," arXiv:2508.15529, 2025.

*PGSR không thuộc mục này vì không phải phương pháp cho cảnh lái xe. Trích ở phần Phương pháp, chỗ định nghĩa pháp tuyến của Gaussian (trục ngắn nhất, lật về phía camera):*
D. Chen, *et al.*, "PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction," *IEEE TVCG*, 2024. arXiv:2406.06521.
