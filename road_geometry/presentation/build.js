// Dựng presentation/SplatAD_mat_duong_084.pptx
//   NODE_PATH=<thư mục có pptxgenjs>/node_modules node road_geometry/presentation/build.js <đường dẫn apply_theme.js>
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.argv[2]);

const OUT = path.join(__dirname, "SplatAD_mat_duong_084.pptx");
const F = (n) => path.join(__dirname, "figs", n);

const THEME = {
  name: "Xanh bien pastel", headFontFace: "Segoe UI", bodyFontFace: "Segoe UI",
  colors: {
    dk1: "17405E", lt1: "FFFFFF", dk2: "2F6F97", lt2: "EAF5FC",
    accent1: "5FA8D3", accent2: "9CCBE8", accent3: "F2A48F", accent4: "CFE6F5",
    accent5: "C8553D", accent6: "4F6B7E", hlink: "2F6F97", folHlink: "4F6B7E",
  },
};
const H = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Xử lý mặt đường trong SplatAD";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const INK = C.text1, MID = C.text2, WHITE = C.background1, CARD = C.background2;
const BLUE = C.accent1, PASTEL = C.accent2, CORAL = C.accent3, PALE = C.accent4, RED = C.accent5, MUTE = C.accent6;

// ---------- layout ----------
const titlePh = (color) => ({ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.38, w: 12.13, h: 0.72, fontSize: 36, bold: true, color, margin: 0, valign: "middle", align: "left" }, text: "Tiêu đề" } });
const subPh = (color) => ({ placeholder: { options: { name: "sub", type: "body", x: 0.6, y: 1.1, w: 12.13, h: 0.42, fontSize: 16, color, margin: 0, valign: "middle", align: "left", bullet: false }, text: "Ý chính" } });
pres.defineSlideMaster({
  title: "Bia", background: { color: INK },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.45, w: 6.1, h: 2.2, fontSize: 40, bold: true, color: WHITE, margin: 0, valign: "bottom", align: "left" }, text: "Tiêu đề" } },
    { placeholder: { options: { name: "sub", type: "body", x: 0.7, y: 3.85, w: 6.0, h: 1.0, fontSize: 18, color: PASTEL, margin: 0, valign: "top", align: "left", bullet: false }, text: "Phụ đề" } },
    { placeholder: { options: { name: "info", type: "body", x: 0.7, y: 5.75, w: 6.0, h: 1.0, fontSize: 14, color: PALE, margin: 0, valign: "top", align: "left", bullet: false }, text: "Thông tin" } },
  ],
});
const foot = (t, color) => ({ text: { text: t, options: { x: 0.6, y: 7.03, w: 9, h: 0.28, fontSize: 10, color, margin: 0, valign: "middle" } } });
pres.defineSlideMaster({
  title: "Noi dung", background: { color: WHITE },
  objects: [titlePh(INK), subPh(MID), foot("Xử lý mặt đường trong SplatAD  |  PandaSet scene 084", MUTE)],
  slideNumber: { x: 12.23, y: 7.08, w: 0.5, h: 0.28, fontSize: 10, color: MUTE, align: "right", margin: 0 },
});
pres.defineSlideMaster({
  title: "Ket luan", background: { color: INK },
  objects: [titlePh(WHITE), subPh(PASTEL)],
  slideNumber: { x: 12.23, y: 7.08, w: 0.5, h: 0.28, fontSize: 10, color: PALE, align: "right", margin: 0 },
});

// ---------- tiện ích ----------
let nObj = 0;
const nm = (p) => `${p} ${++nObj}`;
let section = null;
const sec = (t) => { section = t; pres.addSection({ title: t }); };
function slide(title, sub, notes, master = "Noi dung") {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (sub) s.addText(sub, { placeholder: "sub" });
  s.addNotes(notes);
  return s;
}
const txt = (s, t, x, y, w, h, o = {}) => s.addText(t, Object.assign({ x, y, w, h, isTextBox: true, margin: 0, fontSize: 14, color: INK, valign: "top", align: "left", objectName: nm("Chữ") }, o));
const card = (s, x, y, w, h, fill = CARD, o = {}) => s.addShape(pres.ShapeType.roundRect, Object.assign({ x, y, w, h, rectRadius: 0.1, fill: { color: fill }, line: { color: fill, width: 0.5 }, objectName: nm("Thẻ") }, o));
const box = (s, t, x, y, w, h, fill, o = {}) => s.addText(t, Object.assign({ shape: pres.ShapeType.roundRect, rectRadius: 0.1, x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0.5 }, isTextBox: true, fontSize: 14, color: INK, align: "center", valign: "middle", margin: 4, objectName: nm("Khối") }, o));
const arrow = (s, x1, y1, x2, y2, color = MID, o = {}) => s.addShape(pres.ShapeType.line, Object.assign({
  x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1,
  line: { color, width: 2, endArrowType: "triangle" }, objectName: nm("Mũi tên") }, o));
const num = (s, n, x, y, fill = BLUE, d = 0.42, color = WHITE) => s.addText(String(n), { shape: pres.ShapeType.ellipse, x, y, w: d, h: d, fill: { color: fill }, isTextBox: true, fontSize: 14, bold: true, color, align: "center", valign: "middle", margin: 0, objectName: nm("Số") });
const img = (s, f, x, y, w, h, alt) => s.addImage({ path: F(f), x, y, w, h, altText: alt, objectName: nm("Ảnh") });
const cap = (s, t, x, y, w, o = {}) => txt(s, t, x, y, w, 0.3, Object.assign({ fontSize: 12, color: MUTE, valign: "middle" }, o));
const bul = (arr, o = {}) => arr.map((t, i) => ({ text: t, options: Object.assign({ bullet: true, breakLine: i < arr.length - 1, paraSpaceAfter: 6 }, o) }));
const AR = 506 / 960;            // tỉ lệ khung ảnh render
const BASE = H.accent3, E2 = H.accent2, E3 = H.dk2, E2NF = H.accent1, END = H.accent6;
function chartBase(o) {
  return Object.assign({
    barDir: "col", barGrouping: "clustered", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
    catAxisLabelColor: H.dk1, valAxisLabelColor: H.accent6, dataLabelColor: H.dk1, legendColor: H.dk1, titleColor: H.dk1,
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 11, legendFontSize: 12, titleFontSize: 14,
    valGridLine: { color: H.accent4, size: 0.5 }, catGridLine: { style: "none" }, valAxisLineShow: false,
    showTitle: true, showValue: true, dataLabelPosition: "outEnd", showLegend: true, legendPos: "b",
  }, o);
}
// bảng: header xanh, hàng xen kẽ nhạt
function table(s, rows, x, y, w, colW, o = {}) {
  const fs = o.fontSize || 14;
  const data = rows.map((r, i) => r.map((c, j) => {
    const obj = typeof c === "object" ? c : { text: c };
    const base = { fontSize: fs, color: INK, valign: "middle", align: j === 0 || o.left ? "left" : "center", margin: [0.04, 0.1, 0.04, 0.1], border: [{ type: "solid", pt: 0.5, color: H.accent4 }, { type: "none" }, { type: "solid", pt: 0.5, color: H.accent4 }, { type: "none" }], fill: { color: i === 0 ? PASTEL : (i % 2 ? WHITE : CARD) }, bold: i === 0 };
    return { text: obj.text, options: Object.assign(base, obj.options || {}) };
  }));
  s.addTable(data, { x, y, w, colW, rowH: o.rowH, objectName: nm("Bảng"), autoPage: false });
}
const B = (t, o = {}) => ({ text: t, options: Object.assign({ bold: true }, o) });

// ==================== 1. BÌA ====================
sec("Mở đầu");
{
  const s = pres.addSlide({ masterName: "Bia", sectionTitle: section });
  s.addText("Xử lý mặt đường\ntrong SplatAD", { placeholder: "title" });
  s.addText("Giám sát độ sâu mặt đường từ lidar cho 3D Gaussian Splatting. Thí nghiệm trên PandaSet scene 084", { placeholder: "sub" });
  s.addText("Người trình bày: ……………    Lớp: ……………\nGiảng viên hướng dẫn: ……………    Ngày: ……………", { placeholder: "info" });
  img(s, "front_gt_rgb.jpg", 7.3, 0.75, 5.5, 5.5 * AR, "Ảnh camera trước của PandaSet scene 084");
  img(s, "front_e3_depth.jpg", 7.3, 3.85, 5.5, 5.5 * AR, "Độ sâu render của E3 trên cùng khung hình");
  s.addNotes("Em xin trình bày đề tài xử lý mặt đường trong SplatAD. Ảnh trên là ảnh thật của camera trước, scene 084. Ảnh dưới là độ sâu mà phương pháp của em render ra ở cùng khung hình. Câu hỏi của đề tài: mô hình render ảnh đẹp thì hình học mặt đường đã đúng chưa? (Thông tin người trình bày để trống, cần điền.)");
}

// ==================== 2. TÓM TẮT ====================
{
  const s = slide("Ảnh đẹp chưa chắc hình học đúng", "Tóm tắt: giám sát độ sâu mặt đường bằng lidar sửa được hình học, đổi lại ảnh giảm nhẹ",
    "Tóm tắt một phút. Vấn đề: SplatAD render mặt đường trông đẹp, nhưng trong vùng 0–10 m thì 45% đến 77% pixel mặt đường có độ sâu sai hơn 15% (tùy camera). Giải pháp: em lấy độ sâu đích D* từ bản đồ độ cao lidar và đặt lên tia camera (E2), sau đó ép Gaussian mặt đường dẹt và đúng hướng (E3). Kết quả: tỉ lệ sai còn tối đa 1,1%. Cái giá: PSNR giảm 0,18 đến 0,28 dB, LPIPS tăng 7 đến 10%. Giới hạn: mới chạy một scene, một seed, chưa đo lidar.");
  const it = [
    ["Vấn đề", "45–77%", "pixel mặt đường 0–10 m của SplatAD sai độ sâu hơn 15%", CORAL],
    ["Giải pháp", "E2 + E3", "độ sâu đích D* từ lidar, rồi ép Gaussian mặt đường dẹt và đúng hướng", PALE],
    ["Kết quả", "≤ 1,1%", "pixel mặt đường 0–10 m còn sai, trên cả 3 camera đo", PASTEL],
    ["Cái giá", "−0,18 dB", "PSNR của E3, còn E2 là −0,28 dB. LPIPS tăng thêm 7⁠–⁠10%", PALE],
  ];
  it.forEach((a, i) => {
    const x = 0.6 + i * 3.11;
    card(s, x, 1.95, 2.8, 3.3, a[3]);
    txt(s, a[0], x + 0.25, 2.15, 2.3, 0.4, { fontSize: 16, bold: true, valign: "middle" });
    txt(s, a[1], x + 0.25, 2.7, 2.4, 0.9, { fontSize: 34, bold: true, valign: "middle", fit: "none" });
    txt(s, a[2], x + 0.25, 3.75, 2.35, 1.3, { fontSize: 15 });
  });
  card(s, 0.6, 5.6, 12.13, 1.05, CARD);
  txt(s, [{ text: "Giới hạn: ", options: { bold: true } }, { text: "1 scene, 1 seed, chưa đo lidar và chưa so trực tiếp với số trong bài SplatAD. Mọi số liệu là trên frame giữ lại để đánh giá (không dùng để train)." }], 0.85, 5.6, 11.6, 1.05, { fontSize: 15, valign: "middle" });
}

// ==================== 3. MOTIVATION ====================
sec("A. Motivation");
{
  const s = slide("Mô phỏng cần ảnh đẹp và độ sâu đúng", "Mô phỏng xe tự lái dùng lại hình học đã học khi đổi góc nhìn, đổi làn và render lidar",
    "Để kiểm thử xe tự lái, ta tái tạo một cảnh thật thành mô hình 3D rồi render lại từ góc nhìn khác. Ảnh đúng góc camera thì chỉ cần màu đúng. Nhưng khi đổi làn, mô phỏng lidar hay đặt thêm vật thể lên đường, ta dùng tới hình học. Mặt đường là vùng lớn và nằm sát xe nhất, nên sai ở đây ảnh hưởng tới tất cả các ứng dụng đó. Em chọn SplatAD vì theo tác giả đây là phương pháp 3DGS đầu tiên render được cả camera lẫn lidar cho cảnh động, thời gian thực.");
  box(s, [{ text: "Dữ liệu ghi từ xe", options: { bold: true, breakLine: true } }, { text: "6 camera + lidar" }], 0.6, 2.95, 2.35, 1.2, PALE, { fontSize: 16 });
  arrow(s, 3.05, 3.55, 3.65, 3.55);
  box(s, [{ text: "SplatAD", options: { bold: true, fontSize: 20, breakLine: true } }, { text: "Gaussian tĩnh + xe cộ động" }], 3.75, 2.75, 2.55, 1.6, PASTEL, { fontSize: 15 });
  arrow(s, 6.4, 3.3, 7.0, 2.55); arrow(s, 6.4, 3.8, 7.0, 4.55);
  box(s, [{ text: "Render camera", options: { bold: true } }], 7.1, 2.15, 2.2, 0.8, PALE, { fontSize: 16 });
  box(s, [{ text: "Render lidar", options: { bold: true } }], 7.1, 4.15, 2.2, 0.8, PALE, { fontSize: 16 });
  txt(s, "Hình học dùng ở đâu?", 9.75, 1.85, 3.0, 0.4, { fontSize: 16, bold: true });
  [["Đổi góc nhìn, đổi làn", "điểm trên đường phải nằm đúng chỗ"], ["Mô phỏng lidar", "khoảng cách tới đường là giá trị đo"], ["Đặt vật thể lên đường", "bánh xe phải chạm mặt đường"]].forEach((a, i) => {
    const y = 2.45 + i * 1.0;
    num(s, i + 1, 9.75, y + 0.05);
    txt(s, [{ text: a[0], options: { bold: true, breakLine: true } }, { text: a[1] }], 10.32, y - 0.05, 2.6, 0.85, { fontSize: 14 });
  });
  card(s, 0.6, 5.6, 12.13, 1.05, CARD);
  txt(s, [{ text: "Mặt đường là vùng lớn và sát xe nhất. ", options: { bold: true } }, { text: "Trong một ảnh camera trước của scene 084, đường chiếm khoảng 42% ảnh (phân đoạn SegFormer), nên lỗi hình học ở đây ảnh hưởng rộng." }], 0.85, 5.6, 11.6, 1.05, { fontSize: 15, valign: "middle" });
}

// ==================== 4. LỖI ====================
{
  const s = slide("Ảnh đẹp nhưng độ sâu mặt đường sai", "SplatAD gốc, frame đánh giá 20: màu giống ảnh thật, còn độ sâu thủng từng mảng (vàng = xa, tím = gần)",
    "Đây là SplatAD gốc, huấn luyện đầy đủ 30.001 bước. Hàng trên là ảnh render, hàng dưới là độ sâu ở cùng góc nhìn. Màu thì gần như giống ảnh thật. Nhưng độ sâu có các mảng vàng trên đường, nghĩa là mô hình tin mặt đường ở đó xa hơn thực tế nhiều. Trong vùng 0–10 m, tỉ lệ pixel mặt đường sai hơn 15% là 45% ở camera trước, 77% ở camera trái, 66% ở camera phải. PSNR không thấy được lỗi này.");
  const w = 4.35, h = w * AR;
  txt(s, "Camera trước", 0.6, 1.7, w, 0.35, { fontSize: 14, bold: true, valign: "middle" });
  txt(s, "Camera trái", 5.1, 1.7, w, 0.35, { fontSize: 14, bold: true, valign: "middle" });
  img(s, "front_base_rgb.jpg", 0.6, 2.08, w, h, "Ảnh render SplatAD, camera trước");
  img(s, "left_base_rgb.jpg", 5.1, 2.08, w, h, "Ảnh render SplatAD, camera trái");
  img(s, "front_base_depth.jpg", 0.6, 4.5, w, h, "Độ sâu SplatAD, camera trước");
  img(s, "left_base_depth.jpg", 5.1, 4.5, w, h, "Độ sâu SplatAD, camera trái");
  card(s, 9.75, 2.08, 2.98, 4.71, CARD);
  txt(s, "Pixel đường 0–10 m sai độ sâu > 15%", 9.97, 2.2, 2.6, 0.65, { fontSize: 14, bold: true });
  [["Trước", "45,0%"], ["Trái", "76,9%"], ["Phải", "65,8%"]].forEach((a, i) => {
    const y = 2.95 + i * 1.22;
    txt(s, a[1], 9.97, y, 2.6, 0.75, { fontSize: 38, bold: true, color: RED, valign: "middle" });
    txt(s, `camera ${a[0].toLowerCase()}`, 9.97, y + 0.75, 2.6, 0.3, { fontSize: 14, valign: "middle" });
  });
}

// ==================== 5. NGUYÊN NHÂN ====================
{
  const s = slide("Vì sao mặt đường bị “rò”", "Tia camera lọt qua lớp đường mờ rồi lấy màu từ Gaussian chìm dưới đất: màu đúng, vị trí sai",
    "Độ sâu render là trung bình có trọng số của các Gaussian trên tia. Nếu Gaussian mặt đường mờ, một phần trọng số rơi vào các Gaussian nằm dưới đất. Ảnh vẫn đúng màu vì các Gaussian đó cũng được tối ưu theo màu. Có bốn nguyên nhân cộng lại. A: SplatAD chỉ giám sát độ sâu trên tia lidar, không có trên tia camera. B: vùng đường ít hoa văn nên nhiều cách sắp Gaussian cho cùng một ảnh. B': SplatAD thêm 300 nghìn điểm khởi tạo ngẫu nhiên trong hộp cảnh, khoảng một nửa nằm dưới đất; em bỏ 139.060 điểm nằm sâu hơn 0,5 m. B'': regularizer MCMC phạt độ đục, làm lớp đường mờ: trung vị độ đục lớp sát đất của base là 0,22, trong khi E2 và E3 đạt 1,00.");
  // sơ đồ tia
  card(s, 0.6, 1.8, 6.9, 4.95, CARD);
  s.addShape(pres.ShapeType.rect, { x: 0.6, y: 4.55, w: 6.9, h: 2.2, fill: { color: PALE }, line: { color: PALE, width: 0.5 }, objectName: "Lòng đất" });
  s.addShape(pres.ShapeType.line, { x: 0.6, y: 4.55, w: 6.9, h: 0, line: { color: INK, width: 2 }, objectName: "Mặt đường" });
  txt(s, "mặt đường thật", 5.7, 4.18, 1.7, 0.32, { fontSize: 13, bold: true, align: "right" });
  box(s, "camera", 0.85, 2.0, 1.1, 0.5, INK, { color: WHITE, fontSize: 13 });
  s.addShape(pres.ShapeType.line, { x: 1.95, y: 2.4, w: 1.95, h: 2.15, line: { color: INK, width: 2 }, objectName: "Tia đúng" });
  s.addShape(pres.ShapeType.line, { x: 3.9, y: 4.55, w: 1.2, h: 1.32, line: { color: RED, width: 2, dashType: "dash", endArrowType: "triangle" }, objectName: "Tia lọt" });
  [2.0, 2.7, 3.4, 4.1, 4.8].forEach((x) => s.addShape(pres.ShapeType.ellipse, { x, y: 4.43, w: 0.62, h: 0.24, fill: { color: BLUE, transparency: 60 }, line: { color: BLUE, width: 0.75 }, objectName: nm("Gaussian mờ") }));
  [[4.55, 5.75], [5.1, 5.95], [4.85, 6.15]].forEach((p) => s.addShape(pres.ShapeType.ellipse, { x: p[0], y: p[1], w: 0.6, h: 0.36, fill: { color: CORAL }, line: { color: RED, width: 0.75 }, objectName: nm("Gaussian chìm") }));
  s.addShape(pres.ShapeType.ellipse, { x: 3.8, y: 4.45, w: 0.2, h: 0.2, fill: { color: INK }, line: { color: WHITE, width: 1 }, objectName: "Điểm đúng" });
  txt(s, "độ sâu đúng D*", 1.85, 4.0, 1.5, 0.32, { fontSize: 13, bold: true, color: MID, align: "left" });
  txt(s, "Gaussian đường mờ, độ đục trung vị 0,22", 0.8, 4.85, 2.8, 0.6, { fontSize: 13 });
  txt(s, "Gaussian dưới đất kéo độ sâu ra xa", 2.2, 6.2, 2.4, 0.5, { fontSize: 13, color: RED, bold: true });
  const why = [
    ["A", "Tia camera không có giám sát độ sâu", "SplatAD chỉ phạt sai khoảng cách trên tia lidar"],
    ["B", "Màu đường khá đều", "nhiều cách sắp Gaussian cho ra cùng một ảnh"],
    ["B′", "Khởi tạo có điểm dưới đất", "300 nghìn điểm ngẫu nhiên, khoảng một nửa dưới đất"],
    ["B″", "MCMC phạt độ đục", "đẩy lớp đường thành bán trong suốt"],
  ];
  why.forEach((a, i) => {
    const y = 1.8 + i * 1.27;
    card(s, 7.8, y, 4.93, 1.12, i === 0 ? PASTEL : CARD);
    num(s, a[0], 8.0, y + 0.3, INK, 0.52);
    txt(s, [{ text: a[1], options: { bold: true, breakLine: true, fontSize: 15 } }, { text: a[2], options: { fontSize: 14 } }], 8.72, y + 0.08, 3.9, 0.96, { valign: "middle" });
  });
}

// ==================== 6. RELATED: dòng chính ====================
sec("B. Related work");
{
  const s = slide("Từ 3DGS đến SplatAD", "Ba bước dẫn tới mô hình nền của đề tài",
    "3DGS (2023) biểu diễn cảnh bằng các Gaussian 3D và render thời gian thực, nhưng cho cảnh tĩnh và chỉ camera. NeuRAD (arXiv 2311.15260) là NeRF cho xe tự lái, mô hình hóa camera lẫn lidar và xe động. SplatAD (arXiv 2411.16816) đưa các ý của NeuRAD sang 3DGS. Số của SplatAD trên PandaSet là số tác giả báo cáo, trung bình 10 cảnh, và scene 084 nằm trong 10 cảnh đó. Em không so số của em với các số này vì em chỉ chạy một cảnh.");
  const st = [
    ["3DGS", "2023", "Cảnh = triệu Gaussian 3D", "Render rất nhanh; cảnh tĩnh, chỉ ảnh camera", PALE],
    ["NeuRAD", "arXiv 2311.15260", "NeRF cho xe tự lái", "Mô hình hóa cả camera, lidar và xe động", PALE],
    ["SplatAD", "arXiv 2411.16816", "3DGS cho camera + lidar", "Rolling shutter, cường độ và mất tia lidar; thời gian thực", PASTEL],
  ];
  st.forEach((a, i) => {
    const x = 0.6 + i * 4.25;
    card(s, x, 1.85, 3.63, 2.5, a[4]);
    txt(s, [{ text: a[0], options: { bold: true, fontSize: 24, breakLine: true } }, { text: a[1], options: { fontSize: 12, color: MUTE } }], x + 0.25, 1.95, 3.1, 0.85);
    txt(s, [{ text: a[2], options: { bold: true, breakLine: true } }, { text: a[3] }], x + 0.25, 2.95, 3.15, 1.3, { fontSize: 15 });
    if (i < 2) arrow(s, x + 3.7, 3.1, x + 4.18, 3.1);
  });
  table(s, [["PandaSet, NVS", "PSNR ↑", "SSIM ↑", "LPIPS ↓"], ["NeuRAD", "25,80", "0,753", "0,250"], [B("SplatAD"), B("26,76"), B("0,815"), B("0,193")]], 0.6, 4.7, 7.3, [3.4, 1.3, 1.3, 1.3], { rowH: 0.48, fontSize: 15 });
  txt(s, bul(["SplatAD làm tốt ảnh lẫn lidar trên cùng một mô hình", "Nhưng không có thành phần riêng cho mặt đường", "Scene 084 là 1 trong 10 cảnh PandaSet của bài báo"]), 8.35, 4.7, 4.38, 1.9, { fontSize: 15 });
  cap(s, "Số tác giả báo cáo (SplatAD, arXiv 2411.16816), trung bình 10 cảnh. Em không so trực tiếp vì chỉ chạy 1 cảnh.", 0.6, 6.35, 7.4, { h: 0.45, fontSize: 11 });
}

// ==================== 7. BA HƯỚNG ====================
{
  const s = slide("Ba hướng xử lý mặt đường", "Các bài gần đây ép mặt đường phẳng, cho thêm độ sâu, hoặc sửa cách tính độ sâu",
    "Em chia các công trình thành ba hướng. Hướng một: đưa prior mặt phẳng vào Gaussian mặt đường (AutoSplat, HUGSIM, RoGS). Một điểm đáng chú ý từ HUGSIM: tác giả viết rằng giám sát độ sâu render thôi chưa đủ, vì Gaussian sai hình học vẫn có thể render ra bản đồ độ sâu trông đúng. Đây là lý do em có thêm bước E3. Đồng thời trong bảng ablation của HUGSIM, bỏ ràng buộc mặt đất thì PSNR lại cao hơn (28,03 so với 27,44) nhưng KID ở góc ngoại suy xấu hơn (0,249 so với 0,196): có đánh đổi giống kết quả của em. Hướng hai: giám sát độ sâu dày (TCLC-GS, D²GS). Hướng ba: cách tính độ sâu không lệch (PGSR). Các bài mới hơn: ExtraGS dùng Road Surface Gaussian với SDF, ReconDreamer++ tinh chỉnh mặt đất, BEV-GS và RoadVGGT tái tạo mặt đường feed-forward.");
  const L = (t) => ({ text: t });
  table(s, [
    ["Hướng", "Bài tiêu biểu", "Ý tưởng", "Bằng chứng trong bài", "Chưa giải quyết"],
    [B("Prior phẳng"), "AutoSplat, HUGSIM, RoGS", "Ép Gaussian đường dẹt, hướng lên, độ cao trơn", "HUGSIM bỏ ràng buộc: KID ngoại suy 0,196 → 0,249, PSNR 27,44 → 28,03", "Đánh đổi PSNR; AutoSplat và HUGSIM không render lidar"],
    [B("Độ sâu dày"), "TCLC-GS, D²GS", "Độ sâu từ lưới lidar, hoặc từ diffusion (không cần lidar)", "AbsRel: TCLC-GS 0,37 → 0,03; D²GS có Road Node 0,1535 → 0,1303", "Em chưa thấy số đo riêng cho mặt đường sát xe"],
    [B("Độ sâu không lệch"), "PGSR", "Độ sâu = khoảng cách tới mặt phẳng Gaussian", "F1 trên TnT: 0,38 → 0,52", "Không nhắm tới cảnh lái xe có lidar"],
  ], 0.6, 1.75, 12.13, [1.5, 1.75, 2.75, 3.4, 2.73], { left: true, fontSize: 14, rowH: [0.45, 1.05, 1.05, 0.85] });
  card(s, 0.6, 5.5, 12.13, 1.3, CARD);
  txt(s, [{ text: "Mới hơn: ", options: { bold: true } }, { text: "ExtraGS (Road Surface Gaussian + SDF), ReconDreamer++ (tinh chỉnh mặt đất, có thử PandaSet), DHGS (tách đường, giám sát SDF), BEV-GS và RoadVGGT (feed-forward).", options: { breakLine: true } }, { text: "Bài học cho em: ", options: { bold: true } }, { text: "HUGSIM nhận xét độ sâu render có thể trông đúng dù Gaussian sai, nên em sửa cả độ sâu (E2) lẫn Gaussian (E3)." }], 0.85, 5.5, 11.6, 1.3, { fontSize: 14, valign: "middle" });
}

// ==================== 8. KHOẢNG TRỐNG ====================
{
  const s = slide("Khoảng trống em nhắm tới", "Mặt đường sát xe, trong mô hình render cả camera lẫn lidar",
    "Ma trận này so các bài theo bốn tiêu chí. Dấu chấm đặc là có, gạch là không có hoặc em không thấy trong bài. SplatAD render được lidar nhưng không có ràng buộc mặt đường và không giám sát độ sâu trên tia camera. Các bài còn lại có một trong hai hoặc cả hai nhưng không render lidar. Cột cuối: trong các bài em đọc, em chưa thấy bài nào báo cáo riêng sai số độ sâu mặt đường sát xe; gần nhất là RoGS đo sai số độ cao đường. Vùng sát xe khó vì tia lidar quét thưa ở đó. Cột render lidar của em: em giữ nguyên phần lidar của SplatAD nhưng chưa đo lại chất lượng lidar. Nhận xét dựa trên các bài em đọc, không phải khảo sát toàn bộ.");
  const Y = { text: "●", options: { color: MID, fontSize: 18 } }, N = { text: "–", options: { color: MUTE } };
  const hl = (t) => ({ text: t, options: { fill: { color: PALE }, bold: true } });
  const yh = { text: "●", options: { color: MID, fontSize: 18, fill: { color: PALE } } };
  table(s, [
    ["Phương pháp", "Ràng buộc hình học đường", "Giám sát độ sâu trên ảnh", "Render lidar", "Đo riêng độ sâu đường sát xe"],
    ["SplatAD", N, N, Y, N], ["AutoSplat", Y, N, N, N], ["HUGSIM", Y, N, N, N],
    ["RoGS", Y, { text: "độ cao lidar (tùy chọn)", options: { fontSize: 14 } }, N, { text: "độ cao đường", options: { fontSize: 14 } }], ["TCLC-GS", N, Y, N, N], ["D²GS", Y, Y, N, N],
    [hl("Em (E2 + E3)"), yh, yh, { text: "● chưa đo", options: { color: MID, fill: { color: PALE } } }, yh],
  ], 0.6, 1.8, 7.75, [1.65, 1.6, 1.6, 1.35, 1.55], { fontSize: 14, rowH: [0.72, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.55] });
  cap(s, "● có     – không có, hoặc em không thấy trong bài. “Chưa đo”: giữ nguyên phần lidar của SplatAD, chưa đo lại.", 0.6, 6.4, 7.75, { h: 0.5 });
  img(s, "lidar_road.jpg", 8.75, 1.8, 3.98, 3.98 * AR, "Điểm lidar chiếu lên ảnh camera trước");
  cap(s, "Lidar chiếu lên ảnh: xanh = điểm trên đường, đỏ = không, tím = điểm giả", 8.75, 3.92, 3.98, { h: 0.45, fontSize: 11 });
  card(s, 8.75, 4.55, 3.98, 1.95, PASTEL);
  txt(s, [{ text: "Vì sao sát xe khó?", options: { bold: true, fontSize: 18, breakLine: true } }, { text: "Gần xe, các vòng quét lidar cách xa nhau, phần lớn pixel đường không có điểm đo trực tiếp. Cần một độ sâu đích phủ kín mặt đường." }], 9.0, 4.7, 3.5, 1.65, { fontSize: 15, valign: "middle" });
}

// ==================== 9. GIẢI PHÁP ====================
sec("C. Giải pháp");
{
  const s = slide("Hai bước: sửa độ sâu, rồi làm phẳng", "Gắn vào quá trình train của SplatAD, không sửa mã nguồn gốc",
    "Tổng quan. Từ ảnh camera em lấy mặt nạ đường bằng SegFormer. Từ lidar của các frame train em dựng bản đồ độ cao ô 0,5 m. Cho tia camera cắt bản đồ độ cao ta được D*, độ sâu đích của pixel mặt đường, kể cả nơi lidar không quét tới vì bản đồ được gộp từ nhiều frame. E2 dùng D* để phạt độ sâu trên tia camera, đồng thời sửa khởi tạo và bỏ phạt độ đục ở lớp sát đất. E3 giữ toàn bộ E2 và thêm ràng buộc lên bản thân Gaussian mặt đường. Tất cả cài bằng cách gắn thêm vào lúc chạy, không sửa mã nguồn neurad-studio và splatad. Chi phí train khoảng 60 đến 64 phút mỗi lần trên RTX 6000 Ada.");
  box(s, "Ảnh 6 camera", 0.6, 2.15, 2.0, 0.85, PALE, { fontSize: 15, bold: true });
  box(s, "Lidar (frame train)", 0.6, 3.85, 2.0, 0.85, PALE, { fontSize: 15, bold: true });
  arrow(s, 2.65, 2.57, 3.1, 2.57); arrow(s, 2.65, 4.27, 3.1, 4.27);
  box(s, "Mặt nạ đường\nSegFormer", 3.15, 2.1, 2.1, 0.95, CARD, { fontSize: 14, line: { color: PASTEL, width: 1 } });
  box(s, "Bản đồ độ cao\nô 0,5 m", 3.15, 3.8, 2.1, 0.95, CARD, { fontSize: 14, line: { color: PASTEL, width: 1 } });
  arrow(s, 5.3, 2.6, 5.85, 3.15); arrow(s, 5.3, 4.25, 5.85, 3.7);
  box(s, [{ text: "D*", options: { bold: true, fontSize: 26, breakLine: true } }, { text: "độ sâu đích phủ kín mặt đường" }], 5.95, 2.75, 1.9, 1.4, PASTEL, { fontSize: 14 });
  arrow(s, 7.9, 3.3, 8.5, 2.75); arrow(s, 5.3, 4.5, 8.5, 5.0, BLUE);
  card(s, 8.6, 1.85, 4.13, 1.95, PALE);
  txt(s, [{ text: "E2: sửa độ sâu", options: { bold: true, fontSize: 18, breakLine: true } }, ...bul(["loss độ sâu log trên tia camera", "bỏ điểm khởi tạo dưới đất", "không phạt độ đục lớp sát đất"], { paraSpaceAfter: 2 })], 8.82, 1.93, 3.75, 1.8, { fontSize: 15, valign: "middle" });
  arrow(s, 10.66, 3.85, 10.66, 4.15);
  card(s, 8.6, 4.2, 4.13, 1.65, PASTEL);
  txt(s, [{ text: "E3 = E2 + hình học Gaussian", options: { bold: true, fontSize: 18, breakLine: true } }, ...bul(["dẹt, đúng pháp tuyến", "neo vào mặt đường, thêm điểm giả"], { paraSpaceAfter: 2 })], 8.82, 4.28, 3.75, 1.5, { fontSize: 15, valign: "middle" });
  img(s, "heightmap.png", 0.6, 4.98, 2.9, 2.9 * 215 / 562, "Bản đồ độ cao mặt đất nhìn từ trên");
  cap(s, "Bản đồ độ cao mặt đất, nhìn từ trên. Viền đen: ô đường", 3.7, 5.28, 4.0, { h: 0.5 });
  card(s, 0.6, 6.32, 12.13, 0.55, CARD);
  txt(s, "Đầu ra vẫn là mô hình SplatAD: cùng 5 triệu Gaussian, tốc độ render 34–35 FPS như bản gốc.", 0.85, 6.32, 11.6, 0.55, { fontSize: 15, valign: "middle" });
}

// ==================== 9a. BẢN ĐỒ ĐỘ CAO: CÁCH DỰNG ====================
{
  const s = slide("Bản đồ độ cao: từ điểm lidar đến mặt đất", "Mỗi ô 0,5 m giữ một số duy nhất: độ cao mặt đất h(x, y). Chỉ dùng lidar của frame train",
    "Trang này nói cách dựng bản đồ độ cao mặt đất. Một: đổi mọi điểm lidar của các frame train sang hệ toạ độ chung, p_w = R p + t, rồi gộp lại; bỏ các tia không có phản hồi. Hai: chỉ giữ điểm cách quỹ đạo xe không quá 40 m, còn 3.344.151 điểm. Ba: chia lưới ô 0,5 m, lưới 170 × 446 ô. Ô có từ 3 điểm trở lên lấy phân vị 10% của độ cao: điểm thấp là mặt đất, điểm cao là xe và cây. Không lấy điểm thấp nhất vì nó dễ là nhiễu. Được 52.222 ô. Bốn: bỏ ô sai, ví dụ xe đỗ che hết đất. So với phân vị 30% của vùng 9 × 9 ô: cao hơn quá 0,3 m, thấp hơn quá 0,5 m, hoặc đứng trơ một mình thì bỏ. Bỏ 5.624 ô, còn 46.598. Năm: ô trống cách ô có giá trị không quá 3 m thì lấy giá trị ô gần nhất, được 65.462 ô. Sáu: làm mượt bằng bộ lọc Gauss sigma 1 ô, tức 0,5 m, có trọng số để ô trống không kéo lệch kết quả. Khi dùng, độ cao tại điểm bất kỳ được nội suy song tuyến từ 4 ô gần nhất. Ví dụ bậc 4 cm: sau làm mượt, chênh lớn nhất giữa hai ô cạnh nhau còn 1,6 cm. Lưu ý: bước này không dùng mặt nạ SegFormer; mặt nạ chỉ dùng sau đó để biết ô nào là đường.");
  const W = 3.91, HH = 1.78, X = [0.6, 4.71, 8.82], Y = [1.72, 3.66];
  const steps = [
    ["Gộp điểm lidar", "đổi mọi lượt quét về một hệ toạ độ chung"],
    ["Lọc theo quỹ đạo", "giữ điểm cách xe ≤ 40 m: 3,34 triệu điểm"],
    ["Ô 0,5 m, phân vị 10%", "ô có ≥ 3 điểm: 52.222 ô, bỏ qua xe và cây"],
    ["Bỏ ô sai", "lệch so với 9 × 9 ô quanh nó: còn 46.598 ô"],
    ["Lấp lỗ ≤ 3 m", "lấy độ cao của ô gần nhất: được 65.462 ô"],
    ["Làm mượt, nội suy", "Gauss σ = 1 ô, tra h(x, y) song tuyến"],
  ];
  const dot = (x, y, color, d = 0.08) => s.addShape(pres.ShapeType.ellipse, { x: x - d / 2, y: y - d / 2, w: d, h: d, fill: { color }, line: { color, width: 0.25 }, objectName: nm("Điểm") });
  const sq = (x, y, w, h, color, o = {}) => s.addShape(pres.ShapeType.rect, Object.assign({ x, y, w, h, fill: { color }, line: { color: WHITE, width: 0.75 }, objectName: nm("Ô") }, o));
  const seg = (x1, y1, x2, y2, color, width = 1.75) => s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipV: (y2 < y1) !== (x2 < x1), line: { color, width }, objectName: nm("Nét") });
  steps.forEach((a, i) => {
    const x = X[i % 3], y = Y[Math.floor(i / 3)];
    card(s, x, y, W, HH, CARD);
    num(s, i + 1, x + 0.18, y + 0.17, BLUE);
    txt(s, a[0], x + 0.72, y + 0.15, W - 0.8, 0.46, { fontSize: 16, bold: true, valign: "middle" });
    txt(s, a[1], x + 0.2, y + 0.72, 2.2, 0.95, { fontSize: 14 });
    const gx = x + 2.5, gy = y + 0.72;                     // khung hình nhỏ 1,2 × 0,9
    if (i === 0) [[BLUE, 0], [RED, 0.07], [INK, 0.14]].forEach(([c, k]) => { for (let t = 0; t < 6; t++) dot(gx + 0.1 + t * 0.19 + k * 0.7, gy + 0.45 - 0.12 * Math.sin(t / 1.6) + k, c); });
    if (i === 1) {
      box(s, "", gx, gy + 0.2, 1.2, 0.5, PALE); seg(gx + 0.05, gy + 0.45, gx + 1.15, gy + 0.45, RED, 2);
      [[0.15, 0.3], [0.4, 0.6], [0.62, 0.3], [0.85, 0.62], [1.05, 0.32]].forEach((p) => dot(gx + p[0], gy + p[1], INK));
      [[0.2, 0.06], [0.75, 0.03], [0.5, 0.87], [1.0, 0.85]].forEach((p) => dot(gx + p[0], gy + p[1], PASTEL));
    }
    if (i === 2) {
      [0, 1, 2].forEach((k) => sq(gx + 0.02 + k * 0.4, gy, 0.38, 0.9, k === 1 ? PALE : WHITE, { line: { color: PASTEL, width: 0.75 } }));
      [[0.08, 0.78], [0.2, 0.8], [0.32, 0.77], [0.88, 0.8], [1.0, 0.77], [1.12, 0.79]].forEach((p) => dot(gx + p[0], gy + p[1], INK));
      [[0.5, 0.1], [0.65, 0.22], [0.56, 0.38], [0.7, 0.45], [0.5, 0.76], [0.6, 0.8], [0.7, 0.77]].forEach((p) => dot(gx + p[0], gy + p[1], p[1] < 0.5 ? CORAL : INK));
      seg(gx + 0.44, gy + 0.78, gx + 0.78, gy + 0.78, RED, 2.25);
    }
    if (i === 3) {
      [0.22, 0.24, 0.8, 0.23, 0.2].forEach((h, k) => sq(gx + k * 0.24, gy + 0.9 - h, 0.22, h, k === 2 ? CORAL : BLUE));
      seg(gx + 0.46, gy + 0.3, gx + 0.72, gy + 0.56, RED, 2.5); seg(gx + 0.46, gy + 0.56, gx + 0.72, gy + 0.3, RED, 2.5);
    }
    if (i === 4) {
      for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) { const hole = (r === 1 && (c === 1 || c === 2)) || (r === 0 && c === 2); sq(gx + c * 0.3, gy + r * 0.3, 0.29, 0.29, hole ? CORAL : [BLUE, PASTEL][(r + c) % 2]); }
    }
    if (i === 5) {
      [[0, 0.62, 0.4, 0.62], [0.4, 0.62, 0.4, 0.28], [0.4, 0.28, 0.8, 0.28], [0.8, 0.28, 0.8, 0.5], [0.8, 0.5, 1.2, 0.5]].forEach((p) => seg(gx + p[0], gy + p[1], gx + p[2], gy + p[3], BLUE, 2));
      const c = [[0, 0.61], [0.2, 0.58], [0.4, 0.46], [0.6, 0.36], [0.8, 0.39], [1.0, 0.46], [1.2, 0.49]];
      for (let k = 0; k < 6; k++) seg(gx + c[k][0], gy + c[k][1], gx + c[k + 1][0], gy + c[k + 1][1], RED, 2.25);
    }
  });
  card(s, 0.6, 5.62, 12.13, 1.28, PASTEL);
  txt(s, [B("Bước 6", { fontSize: 16, breakLine: true }), { text: "làm mượt có trọng số" }], 0.85, 5.62, 2.0, 1.28, { fontSize: 14, valign: "middle" });
  const sub = (t) => ({ text: t, options: { subscript: true } }), it = (t) => ({ text: t, options: { italic: true } });
  txt(s, [it("h"), sub("j"), { text: " =" }], 2.95, 5.98, 0.8, 0.55, { fontSize: 22, bold: true, valign: "middle" });
  txt(s, [{ text: "Σ" }, sub("k"), { text: " " }, it("G"), sub("σ"), { text: "(j − k) · " }, it("w"), sub("k"), { text: " · " }, it("z"), sub("k")], 3.75, 5.68, 3.3, 0.55, { fontSize: 20, bold: true, valign: "middle", align: "center" });
  seg(3.75, 6.26, 7.05, 6.26, INK, 1.5);
  txt(s, [{ text: "Σ" }, sub("k"), { text: " " }, it("G"), sub("σ"), { text: "(j − k) · " }, it("w"), sub("k")], 3.75, 6.3, 3.3, 0.55, { fontSize: 20, bold: true, valign: "middle", align: "center" });
  txt(s, [it("w"), sub("k"), { text: " = 1 nếu ô k có độ cao " }, it("z"), sub("k"), { text: ", bằng 0 nếu ô trống, nên ô trống không kéo lệch kết quả.", options: { breakLine: true } }, { text: "Ví dụ: bậc 4 cm sau làm mượt, chênh lớn nhất giữa hai ô cạnh nhau còn 1,6 cm." }], 7.35, 5.62, 5.2, 1.28, { fontSize: 14, valign: "middle" });
}

// ==================== 9b. BẢN ĐỒ ĐỘ CAO: SCENE 084 ====================
{
  const M = JSON.parse(require("fs").readFileSync(F("hm_section.json")));
  const s = slide("Mặt đường không phải một mặt phẳng", "Bản đồ độ cao của scene 084 (run r1): hai nửa đường lệch cao độ, dốc dần ra mép",
    "Đây là bản đồ độ cao thật của scene 084, vẽ từ file road_prior của lần chạy r1. Trục ngang là dọc theo đường, màu là độ cao so với trung vị mặt đường. Vùng màu đậm là ô đường, vùng nhạt là phần còn lại. Đường đỏ là quỹ đạo xe. Biểu đồ dưới là một mặt cắt ngang tại y = 0 m, giữa đoạn đường. Vị trí 0 là xe; chiều cao được kéo giãn để dễ nhìn. Nửa bên trái cao dần, tới hơn 35 cm ở sát dải giữa đường, cách xe khoảng 7 m. Qua dải giữa, độ cao tụt xuống khoảng 15 cm. Phía xe chạy, mặt đường dốc dần xuống rãnh ở mép phải, khoảng −20 cm. Đường đỏ trong biểu đồ là mặt phẳng khớp tốt nhất cho toàn bộ ô đường. Nếu dùng một mặt phẳng thì sai số độ cao trung vị 10 cm, 90% ô dưới 24 cm, 99% dưới 39 cm. Đó là lý do dùng bản đồ theo ô thay vì một mặt phẳng. Độ nghiêng của mặt đường: trung vị 1,3 độ, phân vị 90% là 2,5 độ. Có 23.610 ô đường, khoảng 5.900 m²; 97,1% số ô này có điểm lidar thật trong ±15 cm, trung vị 29 điểm mỗi ô. Ô đường được chọn bằng cách cho mặt nạ SegFormer của 240 ảnh train bỏ phiếu: ít nhất 3 phiếu và ít nhất 60% phiếu là đường.");
  img(s, "hm_height.png", 0.6, 1.68, 7.7, 7.7 * 720 / 1920, "Bản đồ độ cao mặt đất scene 084 nhìn từ trên, vùng đậm là ô đường, đường đỏ là quỹ đạo xe");
  cap(s, "Nhìn từ trên, so với trung vị mặt đường. Màu đậm: ô đường. Đỏ: quỹ đạo xe", 0.6, 4.56, 7.7);
  s.addChart(pres.ChartType.scatter, [
    { name: "X", values: M.dist },
    { name: "Bản đồ độ cao", values: M.map_cm },
    { name: "Một mặt phẳng", values: M.plane_cm },
  ], chartBase({ x: 0.45, y: 4.85, w: 7.9, h: 2.15, title: "Mặt cắt ngang tại y = 0 m: độ cao (cm) theo khoảng cách ngang tới xe (m)", titleFontSize: 12, chartColors: [H.dk2, H.accent5], lineSize: 2.25, lineDataSymbol: "none", showValue: false, dataLabelPosition: undefined, catAxisLabelFontSize: 11, catAxisLabelPos: "low", catAxisCrossesAt: "min", valAxisCrossesAt: "min", catAxisMinVal: -25, catAxisMaxVal: 10, catAxisMajorUnit: 5, catAxisLabelFormatCode: "0", valAxisMinVal: -30, valAxisMaxVal: 45, valAxisMajorUnit: 15, valAxisLabelFormatCode: "0", legendPos: "r", objectName: "Biểu đồ mặt cắt", altText: "Mặt cắt ngang: bản đồ độ cao so với một mặt phẳng" }));
  card(s, 8.65, 1.72, 4.08, 1.75, PALE);
  txt(s, "Lệch nếu dùng một mặt phẳng", 8.9, 1.85, 3.6, 0.35, { fontSize: 16, bold: true, valign: "middle" });
  [["10 cm", "trung vị"], ["24 cm", "phân vị 90%"], ["39 cm", "phân vị 99%"]].forEach((a, i) => {
    txt(s, a[0], 8.9 + i * 1.24, 2.35, 1.2, 0.55, { fontSize: 24, bold: true, color: i ? RED : INK, valign: "middle" });
    txt(s, a[1], 8.9 + i * 1.24, 2.95, 1.2, 0.35, { fontSize: 12, color: MUTE });
  });
  card(s, 8.65, 3.62, 4.08, 1.52, PASTEL);
  txt(s, [B("23.610 ô đường", { fontSize: 18, breakLine: true }), { text: "khoảng 5.900 m². 97,1% số ô có điểm lidar thật trong ±15 cm" }], 8.9, 3.62, 3.65, 1.52, { fontSize: 14, valign: "middle" });
  card(s, 8.65, 5.29, 4.08, 1.58, CARD);
  txt(s, [B("Dốc nhẹ, nhưng không bằng 0", { fontSize: 16, breakLine: true }), { text: "độ nghiêng trung vị 1,3°, phân vị 90% là 2,5°. Bản đồ giữ được các thay đổi này" }], 8.9, 5.29, 3.65, 1.58, { fontSize: 14, valign: "middle" });
}

// ==================== 9c. BẢN ĐỒ ĐỘ CAO: DÙNG LÀM GÌ ====================
{
  const s = slide("Bản đồ độ cao được dùng ở bốn chỗ", "Một bản đồ duy nhất cấp đích cho độ sâu, hướng bề mặt và việc lọc Gaussian",
    "Bản đồ được dùng ở bốn chỗ. Một, D*: với mỗi pixel đường, đi dọc tia p(s) = o + s·d và tính f(s) = p_z − h(p_x, p_y). Lúc đầu tia ở trên mặt đất nên f dương; khi f đổi sang âm là tia vừa chạm đất. Em lấy 256 mốc s từ 0,5 đến 80 m, giãn theo cấp số nhân, tìm mốc đổi dấu đầu tiên rồi chia đôi 12 lần. s tìm được là D*. Hai, pháp tuyến: lấy độ dốc của bản đồ theo x và y rồi chuẩn hoá. Ba, lọc khởi tạo: bỏ 139.060 điểm nằm thấp hơn mặt đất trên 0,5 m. Bốn, chọn lớp mặt đường: Gaussian cách mặt đất không quá 0,3 m. D* kiểm với điểm lidar thật trên đường lệch trung vị 0,3 đến 1,4%. Giới hạn: mỗi vị trí (x, y) chỉ có một độ cao nên không mô tả được cầu vượt; làm mượt làm mờ gờ vỉa hè; giả định mặt đất đứng yên; D* chưa bù rolling shutter. Phân vị 10% làm bản đồ thấp hơn trung vị lidar mặt đường khoảng 1,2 cm: khi chọn lớp mặt đường em cộng bù, còn D* dùng bản đồ chưa bù. Pháp tuyến không bị ảnh hưởng.");
  // sơ đồ tia cắt bản đồ
  card(s, 0.6, 1.72, 6.0, 3.95, CARD);
  txt(s, "D*: tia camera cắt bản đồ độ cao", 0.85, 1.83, 5.5, 0.4, { fontSize: 16, bold: true, valign: "middle" });
  const G = [[0, 0.62], [0.8, 0.56], [1.6, 0.5], [2.4, 0.5], [3.2, 0.42], [4.0, 0.34], [4.8, 0.3], [5.6, 0.3]], gx = 0.8, gy = 4.2, gh = 1.3;
  s.addShape(pres.ShapeType.custGeom, { x: gx, y: gy, w: 5.6, h: gh, fill: { color: PASTEL }, line: { color: BLUE, width: 2 }, objectName: nm("Mặt đất"),
    points: [...G.map((p, i) => ({ x: p[0], y: p[1], moveTo: i === 0 })), { x: 5.6, y: gh }, { x: 0, y: gh }, { close: true }] });
  const O = [1.2, 2.75], K = [4.7, 4.55], k = (K[1] - O[1]) / (K[0] - O[0]);
  s.addShape(pres.ShapeType.line, { x: O[0], y: O[1], w: K[0] - O[0], h: K[1] - O[1], line: { color: INK, width: 2.25 }, objectName: nm("Tia") });
  s.addShape(pres.ShapeType.line, { x: K[0], y: K[1], w: 1.1, h: 1.1 * k, line: { color: MUTE, width: 1.5, dashType: "dash" }, objectName: nm("Tia dưới đất") });
  const pt = (x, y, d, c) => s.addShape(pres.ShapeType.ellipse, { x: x - d / 2, y: y - d / 2, w: d, h: d, fill: { color: c }, line: { color: WHITE, width: 1 }, objectName: nm("Điểm") });
  [0.12, 0.27, 0.45, 0.68].forEach((t) => pt(O[0] + t * (K[0] - O[0]), O[1] + t * (K[1] - O[1]), 0.14, BLUE));
  pt(O[0], O[1], 0.26, INK); pt(K[0], K[1], 0.26, RED); pt(K[0] + 0.75, K[1] + 0.75 * k, 0.14, MUTE);
  txt(s, "camera o", 1.42, 2.44, 1.3, 0.35, { fontSize: 14, bold: true, valign: "middle" });
  txt(s, "f > 0: trên mặt đất", 3.0, 3.02, 2.2, 0.35, { fontSize: 14, color: MID, valign: "middle" });
  txt(s, [B("D*: f đổi dấu")], 4.75, 4.02, 1.75, 0.35, { fontSize: 14, color: RED, valign: "middle" });
  txt(s, "f < 0: dưới đất", 3.75, 5.1, 1.6, 0.32, { fontSize: 14, valign: "middle" });
  txt(s, "mặt đất h(x, y)", 1.0, 5.1, 1.9, 0.32, { fontSize: 14, bold: true, valign: "middle" });
  card(s, 0.6, 5.8, 6.0, 1.08, PASTEL);
  const f = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 18, bold: true }, o) }), sb = { subscript: true };
  txt(s, [f("p(s) = o + s·d,   f(s) = p"), f("z", sb), f(" − h(p"), f("x", sb), f(", p"), f("y", sb), f(")", { breakLine: true }), { text: "Thử 256 mốc từ 0,5 đến 80 m, rồi chia đôi 12 lần", options: { fontSize: 14 } }], 0.85, 5.8, 5.6, 1.08, { valign: "middle" });
  const u = [
    ["1", "Độ sâu đích D*", "lệch trung vị 0,3–1,4% so với điểm lidar thật trên đường"],
    ["2", "Pháp tuyến mặt đường", "n = (−∂h/∂x, −∂h/∂y, 1), chia cho độ dài của nó"],
    ["3", "Lọc điểm khởi tạo", "bỏ 139.060 điểm thấp hơn mặt đất trên 0,5 m"],
    ["4", "Chọn lớp mặt đường", "Gaussian cách mặt đất không quá 0,3 m: |z − h| ≤ 0,3"],
  ];
  u.forEach((a, i) => {
    const y = 1.72 + i * 0.93;
    card(s, 6.85, y, 5.88, 0.82, i === 0 ? PASTEL : PALE);
    num(s, a[0], 7.02, y + 0.2, BLUE);
    txt(s, [B(a[1], { fontSize: 16, breakLine: true }), { text: a[2] }], 7.62, y, 5.0, 0.82, { fontSize: 14, valign: "middle" });
  });
  card(s, 6.85, 5.46, 5.88, 1.42, CARD);
  txt(s, [B("Giới hạn", { fontSize: 16, color: RED, breakLine: true }), ...bul(["mỗi vị trí (x, y) chỉ có một độ cao; gờ vỉa hè bị làm mờ", "coi mặt đất đứng yên, D* chưa bù rolling shutter", "thấp hơn lidar mặt đường khoảng 1,2 cm (do phân vị 10%)"], { paraSpaceAfter: 1 })], 7.05, 5.46, 5.55, 1.42, { fontSize: 14, valign: "middle" });
}

// ==================== 10. E2 ====================
{
  const s = slide("E2: giám sát độ sâu mặt đường từ lidar", "Dựng D* cho pixel đường, rồi phạt độ lệch log giữa độ sâu render và D*",
    "E2 có ba phần. Một: loss độ sâu. ED là độ sâu kỳ vọng render trên tia camera, D* là giao của tia với bản đồ độ cao lidar. Dùng hiệu log để sai số tương đối ở gần và xa được coi như nhau. Trọng số 0,1, bật từ bước 1.000 và tăng dần tới bước 2.000. Hai: bỏ 139.060 điểm khởi tạo nằm sâu hơn 0,5 m dưới mặt đất. Ba: lớp ±0,3 m quanh mặt đất không bị regularizer phạt độ đục. D* so với lidar thật trên điểm đường lệch trung vị 0,3 đến 1,4%. D* ở lúc train dựng từ frame train, D* ở lúc đánh giá dựng từ frame eval.");
  img(s, "mask.jpg", 0.6, 1.75, 4.0, 4.0 * AR, "Mặt nạ đường SegFormer");
  cap(s, "1. Mặt nạ đường (SegFormer)", 0.6, 3.88, 4.0);
  img(s, "front_gt_depth.jpg", 0.6, 4.28, 4.0, 4.0 * AR, "Độ sâu đích D* trên đường");
  cap(s, "2. D* trên đường (hình: D* từ lidar eval, dùng để đo)", 0.6, 6.41, 4.2, { fontSize: 11 });
  card(s, 5.0, 1.75, 7.73, 1.75, PASTEL);
  txt(s, [{ text: "L", options: { italic: true } }, { text: "depth", options: { subscript: true } }, { text: " = 0,1 · mean | log ED − log D* |", options: {} }], 5.25, 1.9, 7.2, 0.7, { fontSize: 26, bold: true, valign: "middle" });
  txt(s, "ED: độ sâu render trên tia camera. Bật từ bước 1.000, tăng dần tới bước 2.000.", 5.25, 2.65, 7.2, 0.7, { fontSize: 15, valign: "middle" });
  const it = [["1", "Loss độ sâu trên tia camera", "sửa nguyên nhân A và B: mặt đường phải đúng khoảng cách"], ["2", "Bỏ 139.060 điểm khởi tạo dưới đất", "điểm nằm sâu hơn 0,5 m (nguyên nhân B′)"], ["3", "Không phạt độ đục lớp ±0,3 m quanh đất", "lớp đường được phép đặc lại (nguyên nhân B″)"]];
  it.forEach((a, i) => {
    const y = 3.68 + i * 0.82;
    num(s, a[0], 5.0, y + 0.12, BLUE, 0.48);
    txt(s, [{ text: a[1], options: { bold: true, fontSize: 16, breakLine: true } }, { text: a[2], options: { fontSize: 14 } }], 5.68, y, 7.0, 0.75, { valign: "middle" });
  });
  card(s, 5.0, 6.36, 7.73, 0.5, CARD);
  txt(s, [{ text: "D* đáng tin: ", options: { bold: true } }, { text: "lệch trung vị 0,3–1,4% so với điểm lidar thật trên đường." }], 5.25, 6.36, 7.3, 0.5, { fontSize: 15, valign: "middle" });
}

// ==================== 11. E3 ====================
{
  const s = slide("E3: Gaussian dẹt, đúng hướng, sát đường", "Gaussian trên ô đường, cách mặt đất ≤ 0,3 m, được ràng buộc để tạo thành mặt đường liền",
    "E2 sửa độ sâu render, nhưng bản thân Gaussian vẫn lộn xộn: trong bảng số, góc giữa pháp tuyến Gaussian và pháp tuyến mặt đường có trung vị 61 độ ở base và 63 độ ở E2. E3 thêm ba loss trọng số 0,1: làm dẹt (trục mỏng nhất không quá 3 mm), đúng hướng (pháp tuyến Gaussian trùng pháp tuyến đường), neo (giữ tâm sát bản đồ độ cao với sai số Huber 3 cm), cộng 2.694 điểm giả ở 675 ô đường chưa có lidar. Hình bên phải: nhìn từ trên, màu tối là đúng hướng. Trung vị giảm còn 1,2 độ. Lưu ý 97,1% ô đường đã có lidar nên điểm giả đóng góp nhỏ ở cảnh này.");
  const c = [["Dẹt", "trục mỏng nhất ≤ 3 mm", "ReLU(log s − log 3 mm), s: trục mỏng nhất"], ["Đúng hướng", "pháp tuyến trùng mặt đường", "1 − |n · n_đường|"], ["Neo sát đường", "tâm ở độ cao lidar", "Huber, δ = 3 cm"], ["Điểm giả", "2.694 điểm ở ô chưa có lidar", "97,1% ô đã có lidar"]];
  c.forEach((a, i) => {
    const y = 1.8 + i * 1.22;
    card(s, 0.6, y, 5.1, 1.07, i % 2 ? CARD : PALE);
    num(s, i + 1, 0.8, y + 0.3, MID, 0.46);
    txt(s, [{ text: a[0], options: { bold: true, fontSize: 16, breakLine: true } }, { text: a[1], options: { fontSize: 14, breakLine: true } }, { text: a[2], options: { fontSize: 13, color: MUTE, italic: true } }], 1.45, y + 0.05, 4.1, 0.97, { valign: "middle" });
  });
  txt(s, "Lệch hướng của Gaussian mặt đường, nhìn từ trên", 6.1, 1.8, 6.6, 0.35, { fontSize: 15, bold: true, valign: "middle" });
  [["normal_base.png", "SplatAD gốc", "61,4°", RED], ["normal_e2.png", "E2", "63,3°", RED], ["normal_e3.png", "E3", "1,2°", MID]].forEach((a, i) => {
    const y = 2.22 + i * 1.42;
    img(s, a[0], 6.1, y, 3.8, 3.8 * 456 / 1236, `Góc lệch pháp tuyến, ${a[1]}`);
    txt(s, a[1], 10.2, y + 0.15, 2.7, 0.35, { fontSize: 14, bold: true, valign: "middle" });
    txt(s, a[2], 10.2, y + 0.48, 2.7, 0.6, { fontSize: 30, bold: true, color: a[3], valign: "middle" });
  });
  img(s, "cbar.png", 6.55, 6.5, 2.6, 0.15, "Thang màu góc lệch 0–90 độ");
  txt(s, "0°", 6.1, 6.42, 0.4, 0.3, { fontSize: 12, align: "right", valign: "middle" });
  txt(s, "90°", 9.25, 6.42, 0.6, 0.3, { fontSize: 12, valign: "middle" });
  cap(s, "Trung vị góc lệch", 10.2, 6.42, 2.7);
}

// ==================== 12. KẾT QUẢ ĐỘ SÂU ====================
sec("D. Kết quả");
{
  const s = slide("Độ sâu sai: 45–77% còn tối đa 1,1%", "Frame giữ lại để đánh giá, vùng đường 0–10 m, 30.001 bước train, 5 triệu Gaussian",
    "Đây là kết quả chính. Cột cam là SplatAD gốc, hai cột xanh là E2 và E3. Tỉ lệ pixel đường sai hơn 15% giảm từ 45,0 / 76,9 / 65,8 xuống 0,2 / 0,2 / 1,1 với E2 và 0,3 / 0,1 / 0,3 với E3. Chỉ số này đo độ sâu so với D* dựng từ lidar của frame đánh giá, không dùng để train. Các 'mảng sáng', tức pixel có độ sâu từ 1,5 lần trở lên, giảm từ 30 đến 66% xuống 0%. Hạn chế của phép đo: D* của đánh giá được dựng cùng cách với D* của loss, nên em dự định so thêm với điểm lidar thô và PandarGT. Ảnh: camera trái, frame 20.");
  s.addChart(pres.ChartType.bar, [
    { name: "SplatAD gốc", labels: ["Camera trước", "Camera trái", "Camera phải"], values: [45.0, 76.9, 65.8] },
    { name: "E2", labels: ["Camera trước", "Camera trái", "Camera phải"], values: [0.2, 0.2, 1.1] },
    { name: "E3", labels: ["Camera trước", "Camera trái", "Camera phải"], values: [0.3, 0.1, 0.3] },
  ], chartBase({ x: 0.5, y: 1.7, w: 6.2, h: 4.3, title: "Pixel đường sai độ sâu > 15% (%)", chartColors: [BASE, E2, E3], dataLabelFormatCode: "0.0", valAxisLabelFormatCode: "0", valAxisMaxVal: 100, valAxisMinVal: 0, valAxisMajorUnit: 25, barGapWidthPct: 50, objectName: "Biểu đồ độ sâu", altText: "Tỉ lệ pixel sai độ sâu theo camera" }));
  const w = 2.85, h = w * AR;
  [["left_gt_depth.jpg", "D* từ lidar (camera trái, frame 20)"], ["left_base_depth.jpg", "SplatAD gốc"], ["left_e2_depth.jpg", "E2"], ["left_e3_depth.jpg", "E3"]].forEach((a, i) => {
    const x = 6.95 + (i % 2) * (w + 0.1), y = 1.75 + Math.floor(i / 2) * 2.05;
    img(s, a[0], x, y, w, h, `Độ sâu camera trái: ${a[1]}`);
    cap(s, a[1], x, y + h + 0.02, w, { bold: i === 1, color: i === 1 ? RED : MUTE });
  });
  card(s, 0.6, 6.15, 12.13, 0.7, CARD);
  txt(s, [{ text: "“Mảng sáng” (độ sâu ≥ 1,5 lần đúng): ", options: { bold: true } }, { text: "gốc 30,4 / 66,4 / 53,5% → E2 và E3 0,0% (trước / trái / phải)" }], 0.85, 6.15, 11.6, 0.7, { fontSize: 15, valign: "middle" });
}

// ==================== 13. PHẲNG + DỊCH LÀN ====================
{
  const s = slide("Mặt đường phẳng, giữ được khi dịch làn", "Camera dịch ngang 0–3 m (góc chưa từng train), xét vùng đường 1–30 m",
    "Trái: pixel sai hơn 15% khi dịch camera sang làn bên. Gốc từ 59,0% lên 65,4%; E2 1,3% lên 6,5%; bản có thêm làm dẹt và đúng hướng (e2nf) 1,0% lên 7,0%; E3 1,2% lên 4,4%. Vậy phần neo và điểm giả trong E3 có giúp ở góc ngoại suy, nhưng camera phải, dịch 3 m thì E2 8,5%, e2nf 16,9%, E3 9,2%, tức E3 hơn e2nf chứ không hơn E2. Phải: lệch pháp tuyến bề mặt render, trung vị, từ 62,2 độ xuống 5,4 đến 5,9 độ; riêng E2 chỉ xuống 52,9 độ, nghĩa là phải có E3 mới phẳng. FID dịch làn 3 m: gốc 101,9; E2 101,0; E3 98,6. FID dịch 2 m gần như bằng nhau (82,8; 85,0; 82,5), nên không nói nhiều về chất lượng ảnh.");
  s.addChart(pres.ChartType.bar, [
    { name: "Dịch 0 m", labels: ["SplatAD gốc", "E2", "E2 + dẹt/hướng", "E3"], values: [59.0, 1.3, 1.0, 1.2] },
    { name: "Dịch 3 m", labels: ["SplatAD gốc", "E2", "E2 + dẹt/hướng", "E3"], values: [65.4, 6.5, 7.0, 4.4] },
  ], chartBase({ x: 0.5, y: 1.7, w: 6.0, h: 3.7, title: "Pixel đường sai độ sâu > 15% (%)", chartColors: [H.accent1, H.dk1], dataLabelFormatCode: "0.0", valAxisLabelFormatCode: "0", valAxisMaxVal: 80, valAxisMinVal: 0, valAxisMajorUnit: 20, barGapWidthPct: 60, objectName: "Biểu đồ dịch làn", altText: "Tỉ lệ pixel sai khi dịch camera" }));
  s.addChart(pres.ChartType.bar, [
    { name: "Lệch pháp tuyến", labels: ["SplatAD gốc", "E2", "E2 + dẹt/hướng", "E3"], values: [62.2, 52.9, 5.4, 5.9] },
  ], chartBase({ x: 6.75, y: 1.7, w: 6.0, h: 3.7, title: "Lệch pháp tuyến bề mặt render (trung vị, độ)", chartColors: [H.accent1], dataLabelFormatCode: "0.0", valAxisLabelFormatCode: "0", valAxisMaxVal: 80, valAxisMinVal: 0, valAxisMajorUnit: 20, barGapWidthPct: 60, showLegend: false, objectName: "Biểu đồ pháp tuyến", altText: "Lệch pháp tuyến bề mặt render" }));
  const w = 2.1, h = w * AR;
  [["front_base_shift.jpg", "Gốc, dịch 2 m"], ["front_e3_shift.jpg", "E3, dịch 2 m"]].forEach((a, i) => {
    img(s, a[0], 0.6 + i * 2.35, 5.55, w, h, a[1]);
    cap(s, a[1], 0.6 + i * 2.35, 5.55 + h, w, { fontSize: 11 });
  });
  card(s, 5.5, 5.5, 7.23, 1.4, CARD);
  txt(s, bul(["E2 sửa độ sâu nhưng chưa phẳng (52,9°); cần E3 hoặc ràng buộc dẹt/hướng", "FID dịch 3 m: 101,9 → 98,6 (E3), dịch 2 m: 82,8 → 82,5", "Mức lệch độ cao trung vị, dịch 0 m: 34,7 cm → 2,2 cm (E3)"], { paraSpaceAfter: 3 }), 5.7, 5.55, 6.85, 1.3, { fontSize: 14, valign: "middle" });
}

// ==================== 14. CÁI GIÁ ====================
{
  const s = slide("Cái giá: ảnh giảm nhẹ", "Trung bình mọi frame đánh giá, 6 camera, so với SplatAD gốc train cùng điều kiện",
    "Cải thiện hình học có giá. PSNR giảm 0,28 dB (E2) và 0,18 dB (E3); LPIPS tăng 7,3% và 9,5%; SSIM giảm 0,010 và 0,006. Riêng trên vùng đường của ba camera trước, trái, phải, PSNR chênh rất ít: E3 so với gốc là −0,10 / −0,08 / +0,12 dB, trung bình khoảng 0. Nguyên nhân LPIPS kém là giả thuyết: khi bỏ phạt độ đục ở cả lớp sát đất, số Gaussian ở lớp sát đất tăng từ 1,75 lên khoảng 3,2 triệu, phần phía trên mặt đất giảm từ 1,85 xuống 0,87 triệu. Thí nghiệm r2 để kiểm chứng đã có mã nhưng chưa chạy. Đây là đánh đổi giống các bài có ràng buộc hình học (HUGSIM: bỏ ràng buộc mặt đất thì PSNR cao hơn).");
  table(s, [
    ["", "PSNR ↑", "SSIM ↑", "LPIPS ↓", "FID 3 m ↓", "FPS"],
    ["SplatAD gốc", "24,17", "0,699", "0,262", "101,9", "34–35"],
    ["E2", "23,89", "0,690", "0,281", "101,0", "34–35"],
    [B("E3"), B("23,99"), B("0,694"), B("0,287"), B("98,6"), B("34–35")],
    ["Chênh E3 − gốc", { text: "−0,18", options: { color: RED, bold: true } }, { text: "−0,006", options: { color: RED, bold: true } }, { text: "+0,025", options: { color: RED, bold: true } }, { text: "−3,3", options: { color: MID, bold: true } }, "≈ 0"],
  ], 0.6, 1.8, 7.1, [1.85, 0.95, 0.95, 1.0, 1.4, 0.95], { fontSize: 15, rowH: 0.48 });
  s.addChart(pres.ChartType.bar, [
    { name: "SplatAD gốc", labels: ["Trước", "Trái", "Phải"], values: [27.45, 25.47, 29.28] },
    { name: "E2", labels: ["Trước", "Trái", "Phải"], values: [27.23, 25.12, 29.05] },
    { name: "E3", labels: ["Trước", "Trái", "Phải"], values: [27.35, 25.39, 29.40] },
  ], chartBase({ x: 7.95, y: 1.65, w: 4.9, h: 3.4, title: "PSNR chỉ trên vùng đường (dB)", chartColors: [BASE, E2, E3], dataLabelFormatCode: "0.0", valAxisLabelFormatCode: "0", valAxisMaxVal: 32, valAxisMinVal: 20, valAxisMajorUnit: 4, barGapWidthPct: 50, dataLabelFontSize: 11, objectName: "Biểu đồ PSNR vùng đường", altText: "PSNR vùng đường theo camera" }));
  cap(s, "Trục PSNR bắt đầu từ 20 dB.", 8.1, 5.05, 4.6, { fontSize: 11 });
  const w = 3.0;
  img(s, "front_base_rgb.jpg", 0.6, 4.65, w, w * AR, "Ảnh render gốc"); img(s, "front_e3_rgb.jpg", 3.75, 4.65, w, w * AR, "Ảnh render E3");
  cap(s, "SplatAD gốc", 0.6, 6.25, w); cap(s, "E3 (frame 20)", 3.75, 6.25, w);
  card(s, 7.1, 5.45, 5.63, 1.4, CARD);
  txt(s, bul(["Vùng đường: E3 so với gốc chỉ lệch −0,10 đến +0,12 dB", "Phần giảm của E3 chủ yếu nằm ngoài vùng đường", "Giả thuyết: Gaussian dồn xuống lớp sát đất (1,75 → 3,19 triệu), cần chạy r2 để kiểm"], { paraSpaceAfter: 2 }), 7.35, 5.5, 5.2, 1.3, { fontSize: 14, valign: "middle" });
}

// ==================== 15. HẠN CHẾ ====================
sec("E. Hạn chế và hướng giải quyết");
{
  const s = slide("Hạn chế và hướng khắc phục", "Cột cuối ghi rõ hướng nào đã có mã, hướng nào mới là đề xuất",
    "Em nêu rõ trạng thái từng mục. Một: mới một scene một seed; khắc phục bằng chạy thêm seed và 9 scene còn lại của bài, chưa chạy. Hai: chưa đo lidar; nvs_check.py đã có mã nhưng chưa chạy. Ba: LPIPS kém, nghi do lớp sát đất được miễn phạt độ đục cả ở ngoài đường; r2 chỉ miễn phạt trên ô đường, có mã, chưa chạy. Bốn: mặt đường vẫn còn rò; thử tắt Gaussian dưới đất thì tỉ lệ sai của E3 tăng lên 56,6 / 44,1 / 73,2%, nghĩa là E3 vẫn dựa vào các Gaussian dưới đất; E3 rò nhiều hơn E2 (21,2 / 12,9 / 26,0%). Đề xuất loss phạt trọng số sau mặt đường, chưa cài. Năm: D* của đánh giá dùng cùng cách với D* của loss; khắc phục bằng so với điểm lidar thô và PandarGT, có mã, chưa chạy.");
  const G = (t) => ({ text: t, options: { align: "center", color: MID, bold: true } });
  table(s, [
    ["Hạn chế", "Bằng chứng", "Hướng khắc phục", { text: "Trạng thái", options: { align: "center" } }],
    [B("1 scene, 1 seed"), "Mọi số chỉ từ scene 084", "Thêm seed và các scene PandaSet của bài báo", G("chưa chạy")],
    [B("Chưa đo lidar"), "Mới đo ảnh và độ sâu trên tia camera", "Đánh giá lidar (nvs_check.py)", G("có mã, chưa chạy")],
    [B("LPIPS kém 7–10%"), "Lớp sát đất: 1,75 → 3,2 triệu Gaussian", "r2: chỉ miễn phạt độ đục trên ô đường", G("có mã, chưa chạy")],
    [B("Mặt đường còn rò"), "Tắt Gaussian dưới đất: E3 sai 44–73%, E2 13–26%", "Loss phạt trọng số sau mặt đường (P4)", G("mới đề xuất")],
    [B("D* đo cùng cách với loss"), "D* lệch lidar thật 0,3–1,4%", "So với điểm lidar thô và PandarGT", G("có mã, chưa chạy")],
  ], 0.6, 1.8, 12.13, [2.6, 3.9, 3.6, 2.03], { left: true, fontSize: 15, rowH: [0.45, 0.72, 0.72, 0.72, 0.72, 0.72] });
  card(s, 0.6, 6.1, 12.13, 0.75, PALE);
  txt(s, [{ text: "Ưu tiên của em: ", options: { bold: true } }, { text: "đo lidar và thêm seed trước, vì cần biết kết quả có ổn định rồi mới tối ưu tiếp LPIPS và rò." }], 0.85, 6.1, 11.6, 0.75, { fontSize: 15, valign: "middle" });
}

// ==================== 16. KẾT LUẬN ====================
sec("F. Kết luận");
{
  const s = slide("Kết luận: giám sát độ sâu là then chốt", "Trên PandaSet scene 084",
    "Ba ý chính. Một: ảnh đẹp không bảo đảm hình học đúng; SplatAD gốc sai độ sâu 45–77% pixel đường gần xe dù ảnh đẹp. Hai: giám sát độ sâu từ lidar (E2) đã giải quyết phần lớn (còn tối đa 1,1%), còn E3 bỏ loss độ sâu (e3_nd, vẫn bỏ khởi tạo dưới đất) thì mặt đường sai 91–96%. Ba: E3 thêm bề mặt phẳng, góc lệch pháp tuyến bề mặt còn 5,9 độ, giữ tốt khi dịch làn 3 m (4,4%). Cái giá: PSNR giảm 0,18 đến 0,28 dB, LPIPS tăng 7–10%. Bước tiếp: đo lidar, thêm seed, thêm scene.", "Ket luan");
  [["1", "Ảnh đẹp chưa chắc hình học đúng", "SplatAD gốc sai độ sâu 45–77% pixel đường 0–10 m"], ["2", "Giám sát độ sâu là yếu tố quyết định", "E2 và E3 còn tối đa 1,1%; E3 không có loss độ sâu sai 91–96%"], ["3", "E3 làm mặt đường phẳng hơn", "lệch pháp tuyến 62° → 5,9°, dịch làn 3 m chỉ sai 4,4%"], ["4", "Đổi lại, chất lượng ảnh giảm", "PSNR −0,18 đến −0,28 dB, LPIPS +7–10%"]].forEach((a, i) => {
    const y = 1.85 + i * 1.0;
    num(s, a[0], 0.6, y + 0.16, PASTEL, 0.52, INK);
    txt(s, [{ text: a[1], options: { bold: true, fontSize: 18, color: WHITE, breakLine: true } }, { text: a[2], options: { fontSize: 15, color: PALE } }], 1.4, y, 6.4, 0.85, { valign: "middle" });
  });
  img(s, "left_base_depth.jpg", 8.5, 1.75, 4.2, 4.2 * AR, "Độ sâu gốc, camera trái"); cap(s, "SplatAD gốc: độ sâu rò", 8.5, 3.98, 4.2, { color: PALE });
  img(s, "left_e3_depth.jpg", 8.5, 4.36, 4.2, 4.2 * AR, "Độ sâu E3, camera trái"); cap(s, "E3: độ sâu liền mạch", 8.5, 6.59, 4.2, { color: PALE });
  txt(s, [{ text: "Bước tiếp theo: ", options: { bold: true, color: PASTEL } }, { text: "đo lidar → thêm seed → thêm scene PandaSet", options: { color: WHITE } }], 0.6, 6.0, 7.2, 0.5, { fontSize: 16, valign: "middle" });
}

// ==================== DỰ PHÒNG ====================
sec("Dự phòng");
{
  const s = slide("Dự phòng 1: kết quả đầy đủ 5 model", "Scene 084, 30.001 bước, frame đánh giá. e3_nd = E3 bỏ loss độ sâu",
    "Bảng đầy đủ cho phần hỏi đáp. Xin lưu ý e3_nd: kết luận ban đầu là prior gây hại đã được em sửa lại. Nguyên nhân là bỏ khởi tạo dưới đất mà thiếu loss độ sâu, xem slide sau.");
  const R = { color: RED, bold: true };
  table(s, [
    ["Chỉ số", "Gốc", "E2", "E2 + dẹt/hướng", "E3", "e3_nd"],
    ["Sai > 15% trước / trái / phải (%)", "45,0 / 76,9 / 65,8", "0,2 / 0,2 / 1,1", "0,1 / 0,1 / 0,3", "0,3 / 0,1 / 0,3", "95,6 / 91,1 / 96,2"],
    ["PSNR / SSIM", "24,17 / 0,699", "23,89 / 0,690", "23,95 / 0,692", "23,99 / 0,694", "24,00 / 0,692"],
    ["LPIPS", "0,262", "0,281", "0,287", "0,287", "0,282"],
    ["FID làn 2 m / 3 m", "82,8 / 101,9", "85,0 / 101,0", "82,9 / 98,8", "82,5 / 98,6", "84,1 / 101,6"],
    ["FID dọc 1 m", "102,2", "101,5", "99,0", "99,5", "97,4"],
    ["FID xoay / dịch xe", "73,0 / 68,7", "76,7 / 70,7", "73,5 / 70,0", "76,1 / 72,1", "74,9 / 69,9"],
    ["Gaussian dưới đất", "66.019", "18.999", "17.943", "18.092", "15.690"],
    ["Gaussian lớp sát đất (triệu)", "1,75", "3,16", "3,20", "3,19", "3,13"],
  ], 0.6, 1.8, 12.13, [3.1, 1.95, 1.75, 1.8, 1.75, 1.78], { fontSize: 14, rowH: 0.47 });
  img(s, "err_base.png", 0.6, 6.17, 2.2, 2.2 * 140 / 384, "Bản đồ sai số gốc"); img(s, "err_e2.png", 3.1, 6.17, 2.2, 2.2 * 140 / 384, "Bản đồ sai số E2"); img(s, "err_e3.png", 5.6, 6.17, 2.2, 2.2 * 140 / 384, "Bản đồ sai số E3");
  cap(s, "Sai số độ sâu trên đường, camera trước, frame 20: gốc, E2, E3 (đỏ = sai nhiều)", 8.0, 6.3, 4.7, { h: 0.5 });
}
{
  const s = slide("Dự phòng 2: ablation", "Kaggle 10.000 bước, frame đánh giá, pixel đường 0–10 m sai > 15% (trước / trái / phải)",
    "Đây là các thí nghiệm 10.000 bước trên Kaggle để tách vai trò từng phần. e0p chỉ bỏ điểm khởi tạo dưới đất mà không có loss độ sâu: sai 95 đến 98%, còn tệ hơn base. e3_nd cũng gần như vậy (93 đến 97%). Vậy e3_nd hỏng được giải thích bởi việc bỏ khởi tạo dưới đất mà thiếu loss độ sâu, và prior bề mặt một mình không sửa được. Em không kết luận prior gây hại. Số ablation 10.000 bước là so trong cùng điều kiện đó, không so với 30.001 bước.");
  s.addChart(pres.ChartType.bar, [
    { name: "Trước", labels: ["Gốc", "e0p: bỏ khởi tạo", "E2", "E3", "e3_nd"], values: [35, 98, 1.0, 0.6, 95] },
    { name: "Trái", labels: ["Gốc", "e0p: bỏ khởi tạo", "E2", "E3", "e3_nd"], values: [81, 95, 0.3, 0.2, 93] },
    { name: "Phải", labels: ["Gốc", "e0p: bỏ khởi tạo", "E2", "E3", "e3_nd"], values: [80, 98, 0.5, 0.5, 97] },
  ], chartBase({ x: 0.5, y: 1.7, w: 7.2, h: 5.0, title: "Pixel đường sai độ sâu > 15% (%)", chartColors: [E3, E2NF, E2], dataLabelFormatCode: "0.#", valAxisLabelFormatCode: "0", valAxisMaxVal: 110, valAxisMinVal: 0, valAxisMajorUnit: 25, barGapWidthPct: 40, objectName: "Biểu đồ ablation", altText: "Ablation 10.000 bước" }));
  card(s, 7.95, 1.8, 4.78, 4.9, CARD);
  txt(s, "Cách đọc", 8.2, 1.95, 4.3, 0.4, { fontSize: 20, bold: true });
  txt(s, bul(["e0p: chỉ bỏ điểm khởi tạo dưới đất, không có loss độ sâu. Sai 95–98%", "e3_nd: E3 bỏ loss độ sâu. Sai 93–97%, gần như e0p", "Vậy việc e3_nd hỏng được giải thích bởi bỏ khởi tạo mà thiếu loss độ sâu", "Prior bề mặt một mình không sửa được lỗi này", "Chưa có bằng chứng prior gây hại", "Ở 10.000 bước: PSNR gốc 23,79, E2 23,75"]), 8.2, 2.5, 4.3, 4.1, { fontSize: 15 });
}
{
  const s = slide("Dự phòng 3: điều kiện thí nghiệm", "Cùng cấu hình cho mọi model, chỉ khác thành phần đang xét",
    "Các điều kiện để tái lập. Chia train và eval 50/50 theo frame; số báo cáo chỉ dùng frame eval, đúng kiểu đánh giá tổng hợp góc nhìn mới. Phiên bản mã: neurad-studio 0d14d8e, splatad 6e31ad7. Bản đồ đường: 23.610 ô 0,5 m, 5.902 m². Mã cài đặt nằm trong thư mục splatad_tools.");
  [["Dữ liệu", ["PandaSet scene 084, 6 camera + lidar", "Chia train / đánh giá 50/50 theo frame", "Mọi số: frame đánh giá (NVS)"]], ["Huấn luyện", ["30.001 bước, 5 triệu Gaussian", "RTX 6000 Ada, 60–64 phút mỗi lần", "1 seed, 5 model (bảng ở Dự phòng 1)"]], ["Mặt đường", ["23.610 ô 0,5 m, tức 5.902 m²", "97,1% ô có điểm lidar", "2.694 điểm giả ở ô chưa có lidar"]], ["Phiên bản", ["neurad-studio 0d14d8e", "splatad 6e31ad7", "Không sửa mã nguồn gốc"]]].forEach((a, i) => {
    const x = 0.6 + (i % 2) * 4.0, y = 1.8 + Math.floor(i / 2) * 2.5;
    card(s, x, y, 3.8, 2.3, i % 3 === 0 ? PALE : CARD);
    txt(s, a[0], x + 0.25, y + 0.12, 3.3, 0.4, { fontSize: 18, bold: true });
    txt(s, bul(a[1], { paraSpaceAfter: 4 }), x + 0.25, y + 0.6, 3.35, 1.6, { fontSize: 14 });
  });
  img(s, "mask.jpg", 8.85, 1.8, 3.88, 3.88 * AR, "Mặt nạ đường"); cap(s, "Mặt nạ đường SegFormer", 8.85, 3.87, 3.88);
  img(s, "lidar_road.jpg", 8.85, 4.3, 3.88, 3.88 * AR, "Lidar trên ảnh"); cap(s, "Điểm lidar: xanh = trên đường", 8.85, 6.37, 3.88);
}

// dọn gói: bỏ khai báo phần không tồn tại trong [Content_Types], đánh lại id hình bị trùng
async function tidy(file) {
  const fs = require("fs"), JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const ctN = "[Content_Types].xml";
  const ct = await zip.file(ctN).async("string");
  zip.file(ctN, ct.replace(/<Override PartName="\/([^"]+)"[^>]*\/>/g, (m, p) => (zip.file(p) ? m : "")), { createFolders: false });
  for (const n of Object.keys(zip.files).filter((f) => /^ppt\/slides\/slide\d+\.xml$/.test(f))) {
    let id = 1;
    const x = await zip.file(n).async("string");
    zip.file(n, x.replace(/<p:cNvPr id="\d+"/g, () => `<p:cNvPr id="${id++}"`), { createFolders: false });
  }
  for (const n of Object.keys(zip.files)) if (zip.files[n].dir) delete zip.files[n];
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  await tidy(OUT);
  console.log("OK", OUT);
})();
