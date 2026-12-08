# Lời thuyết trình: segment mặt đường và bản đồ độ cao

Dùng với `presentation/SplatAD_mat_duong_084.pptx`, trang 10–12. Thời gian khoảng 5–6 phút. Chữ trong *[ngoặc vuông]* là việc cần làm trên slide, không đọc.

---

## 0. Câu dẫn (20 giây)

Muốn sửa độ sâu mặt đường, em cần trả lời hai câu hỏi. Thứ nhất, pixel nào trong ảnh là mặt đường? Thứ hai, mặt đường ở đó cao bao nhiêu? Câu đầu em trả lời bằng ảnh camera, qua bước segment. Câu sau em trả lời bằng lidar, qua bản đồ độ cao. Ghép hai câu trả lời lại, em có độ sâu đúng cho từng pixel mặt đường.

---

## 1. Segment mặt đường (1 phút 15 giây)

*[Chiếu ảnh 3 ô: ảnh gốc, segment, mặt nạ]*

Để biết pixel nào là đường, em dùng SegFormer-B2 đã huấn luyện sẵn trên bộ Cityscapes, là bộ dữ liệu ảnh đường phố. Em không huấn luyện lại mô hình này.

Mỗi ảnh 1920 × 1080 được thu về 1024 × 576 rồi đưa qua mạng. Với mỗi pixel, mạng cho xác suất thuộc từng lớp như đường, xe, cây, vỉa hè. Em chỉ giữ pixel có lớp "đường" và độ tin cậy từ 0,7 trở lên. Sau đó em lấy mẫu thưa, mỗi 4 pixel lấy một, rồi co mặt nạ vào một ô để bỏ phần mép, vì mép là nơi dễ lẫn với vỉa hè và chân xe.

Em chọn cách làm chặt này vì hai loại lỗi có hậu quả khác nhau. Bỏ sót một pixel đường thì chỉ mất một ít giám sát. Còn nhận nhầm xe thành đường thì mô hình sẽ bị ép thân xe xuống mặt đường.

Kết quả là 480 mặt nạ cho 6 camera. Ở camera trước, mặt đường chiếm khoảng 42% ảnh. Khi train, em chỉ dùng mặt nạ của 240 ảnh train.

*Câu chuyển:* Mặt nạ cho biết pixel nào là đường, nhưng chưa cho biết đường ở xa bao nhiêu. Phần đó em lấy từ lidar.

---

## 2. Dựng bản đồ độ cao (1 phút 30 giây) – trang 10

*[Chiếu trang 10, chỉ lần lượt từ ô 1 đến ô 6]*

Lidar đo chính xác nhưng rất thưa: một lượt quét chỉ để lại vài vạch trên mặt đường. Vì vậy em gộp lidar của tất cả frame train lại thành một bản đồ độ cao. Bản đồ là lưới nhìn từ trên xuống, mỗi ô rộng nửa mét và chỉ lưu một số: độ cao mặt đất tại đó.

Bước một, em đưa mọi điểm lidar về cùng một hệ toạ độ. Bước hai, em chỉ giữ điểm cách quỹ đạo xe không quá 40 mét, còn hơn 3,3 triệu điểm.

Bước ba là bước quan trọng nhất. Trong mỗi ô có thể lẫn điểm trên xe và trên cây. Em sắp xếp các điểm theo độ cao rồi lấy mức phân vị 10%. Điểm thấp thường là mặt đất, còn điểm trên xe nằm cao hơn nên bị bỏ qua. Em không lấy điểm thấp nhất, vì chỉ một điểm nhiễu dưới đất cũng làm sai cả ô. Bước này cho 52 nghìn ô.

Bước bốn, em bỏ các ô vẫn sai, ví dụ chỗ xe đỗ che kín mặt đất. Ô nào cao hơn xung quanh quá 30 cm, hoặc thấp hơn quá 50 cm, thì bị loại. Bước năm, ô trống được lấp bằng ô gần nhất, không xa quá 3 mét. Kết quả được hơn 65 nghìn ô.

Bước sáu, em làm mượt bằng bộ lọc Gauss có trọng số. Mỗi ô lấy trung bình với các ô quanh nó, ô gần tính nhiều, ô xa tính ít. "Có trọng số" nghĩa là ô trống không được tính. Ví dụ một bậc nhảy 4 cm, sau khi làm mượt, chênh lớn nhất giữa hai ô cạnh nhau chỉ còn 1,6 cm.

*Câu chuyển:* Có thể có câu hỏi là sao không coi mặt đường là một mặt phẳng cho đơn giản?

---

## 3. Vì sao không dùng một mặt phẳng (50 giây) – trang 11

*[Chiếu trang 11, chỉ bản đồ rồi chỉ biểu đồ]*

Đây là bản đồ thật của scene 084. Vùng đậm là ô đường, vệt đỏ là đường xe chạy.

Biểu đồ dưới là một lát cắt ngang đường. Đường xanh là bản đồ, đường đỏ là mặt phẳng khớp tốt nhất. Hai nửa đường không cùng độ cao, và phía xe chạy dốc dần xuống rãnh ở mép. Nếu dùng một mặt phẳng, một nửa số ô lệch hơn 10 cm, và 10% số ô lệch hơn 24 cm. Vì vậy em dùng bản đồ theo từng ô.

Để biết ô nào là đường, em cho ảnh bỏ phiếu. Mỗi tia từ 240 ảnh train rơi vào ô nào thì bỏ một phiếu "đường" hoặc "không phải đường" cho ô đó. Ô cần ít nhất 3 phiếu đường, và tỉ lệ từ 60% trở lên. Kết quả có 23.610 ô đường, khoảng 5.900 mét vuông. 97% số ô này có điểm lidar thật nằm sát mặt đất.

---

## 4. Bản đồ dùng để làm gì (1 phút) – trang 12

*[Chiếu trang 12, chỉ vào hình tia camera]*

Công dụng chính là tạo độ sâu đích, em gọi là D sao. Từ mỗi pixel mặt đường, em đi dọc tia camera. Lúc đầu tia còn ở trên mặt đất. Đến lúc tia vừa xuống dưới mặt đất thì đó là điểm chạm đường, và khoảng cách tới điểm đó là D sao. Nhờ vậy, từ lidar thưa, em có độ sâu cho gần như mọi pixel đường trong tầm 40 mét. So với điểm lidar thật, D sao lệch trung vị chỉ từ 0,3 đến 1,4%.

Bản đồ còn dùng cho ba việc nữa. Lấy độ dốc của bản đồ, em có pháp tuyến, tức là hướng đúng của mặt đường. So với bản đồ, em bỏ được hơn 139 nghìn điểm khởi tạo nằm sâu dưới đất. Và em biết Gaussian nào thuộc lớp mặt đường: những Gaussian cách mặt đất không quá 30 cm.

---

## 5. Hạn chế (25 giây)

Cách làm này có vài giới hạn. Mỗi vị trí chỉ có một độ cao, nên chưa xử lý được cầu vượt. Làm mượt khiến gờ vỉa hè bị mờ. Kết quả phụ thuộc vào độ đúng của SegFormer. Và bản đồ coi mặt đất là đứng yên.

*Câu chuyển sang E2:* Khi đã có D sao cho từng pixel đường, em dùng nó để giám sát độ sâu khi huấn luyện, là nội dung tiếp theo.

---

# Bản rút gọn (khoảng 1 phút)

Để sửa độ sâu mặt đường, em cần biết pixel nào là đường và đường ở đó cao bao nhiêu.

Câu đầu em dùng SegFormer đã huấn luyện sẵn. Em chỉ giữ pixel đường có độ tin cậy từ 0,7, rồi co mép mặt nạ để tránh lẫn vỉa hè và chân xe.

Câu sau em dùng lidar. Em gộp lidar của mọi frame train, chia mặt đất thành ô nửa mét, mỗi ô lấy mức thấp 10% của độ cao để bỏ qua xe và cây. Sau đó em bỏ ô sai, lấp chỗ trống dưới 3 mét và làm mượt. Em không dùng một mặt phẳng, vì khi đó một nửa số ô đường lệch hơn 10 cm.

Cuối cùng, em cho tia camera của từng pixel đường cắt bản đồ, được độ sâu đích D sao. D sao phủ gần hết mặt đường trong tầm 40 mét và chỉ lệch 0,3 đến 1,4% so với lidar thật. Bản đồ này cũng cho hướng mặt đường, giúp bỏ các điểm khởi tạo dưới đất và chọn ra lớp Gaussian mặt đường.

---

# Câu hỏi có thể gặp

**Segment sai thì sao?** Em hạn chế bằng ngưỡng tin cậy 0,7, co mép, và bỏ phiếu từ nhiều ảnh cho ô đường. Tuy vậy pixel bị gán nhầm là đường vẫn nhận D sao sai, và em chưa đo riêng ảnh hưởng của lỗi này.

**Bản đồ độ cao có dùng mặt nạ SegFormer không?** Không. Bản đồ chỉ dùng lidar. Mặt nạ dùng sau đó, để chọn pixel tính loss và chọn ô đường.

**Có dùng dữ liệu eval khi train không?** Không. Bản đồ để train chỉ dựng từ lidar của frame train. Lúc đánh giá, D sao được dựng riêng từ lidar eval.

**Vì sao phân vị 10%, ô 0,5 m, σ = 1 ô?** Đây là lựa chọn ban đầu, em chưa so với các giá trị khác. Phân vị 10% làm bản đồ thấp hơn lidar mặt đường khoảng 1,2 cm; em cộng bù khi chọn lớp mặt đường, còn D sao dùng bản đồ chưa bù. Pháp tuyến không bị ảnh hưởng, vì cộng một hằng số không đổi độ dốc.

**Xe đang chạy có làm sai bản đồ không?** Phần lớn bị loại nhờ phân vị thấp và bước bỏ ô sai, vì ở frame khác chỗ đó thường trống. Em chưa trừ điểm lidar theo hộp 3D của xe.

**Vì sao lưới bản đồ vẽ đè lên xe?** Do hình vẽ không xét vật che. Bản đồ chỉ mô tả mặt đất. Khi train, pixel trên xe không thuộc mặt nạ đường nên không bị tính loss.
