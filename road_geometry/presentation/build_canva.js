// Dựng presentation/SplatAD_mat_duong_canva.pptx
//   NODE_PATH=<thư mục có pptxgenjs>/node_modules node road_geometry/presentation/build_canva.js <apply_theme.js>
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.argv[2]);
const OUT = path.join(__dirname, "SplatAD_mat_duong_canva.pptx");
const F = (n) => path.join(__dirname, "figs_canva", n);

const THEME = {
  name: "Xanh bien pastel", headFontFace: "Be Vietnam Pro", bodyFontFace: "Be Vietnam Pro",
  colors: { dk1: "17405E", lt1: "FFFFFF", dk2: "2F6F97", lt2: "EAF5FC", accent1: "5FA8D3", accent2: "9CCBE8", accent3: "CFE6F5", accent4: "C8553D", accent5: "F8E3DD", accent6: "4F6B7E", hlink: "2F6F97", folHlink: "4F6B7E" },
};
const H = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Xử lý mặt đường trong SplatAD";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const INK = C.text1, MID = C.text2, WHITE = C.background1, CARD = C.background2, BLUE = C.accent1, PASTEL = C.accent2, PALE = C.accent3, RED = C.accent4, PINK = C.accent5, MUTE = C.accent6;

// ---------- layout ----------
const ph = (name, type, text, o) => ({ placeholder: { options: Object.assign({ name, type, margin: 0, align: "left", valign: "middle", bullet: false }, o), text } });
const head = () => [
  ph("muc", "body", "Mục", { x: 0.6, y: 0.32, w: 8, h: 0.3, fontSize: 12, bold: true, color: MID }),
  ph("title", "title", "Tiêu đề", { x: 0.6, y: 0.62, w: 12.13, h: 0.72, fontSize: 36, bold: true, color: INK }),
  ph("sub", "body", "Ý chính", { x: 0.6, y: 1.36, w: 12.13, h: 0.4, fontSize: 16, color: MID }),
];
pres.defineSlideMaster({ title: "Bia", background: { color: PALE }, objects: [
  ph("title", "title", "Tiêu đề", { x: 0.7, y: 1.2, w: 6.1, h: 2.4, fontSize: 44, bold: true, color: INK, valign: "bottom" }),
  ph("sub", "body", "Phụ đề", { x: 0.7, y: 3.8, w: 5.9, h: 1.1, fontSize: 18, color: MID, valign: "top" }),
  ph("info", "body", "Thông tin", { x: 0.7, y: 5.75, w: 6.0, h: 0.9, fontSize: 14, color: INK, valign: "top" }),
] });
const num = { x: 12.13, y: 7.05, w: 0.6, h: 0.28, fontSize: 10, color: MUTE, align: "right", margin: 0 };
pres.defineSlideMaster({ title: "Noi dung", background: { color: WHITE }, slideNumber: num,
  objects: [...head(), { text: { text: "Xử lý mặt đường trong SplatAD  |  PandaSet scene 084", options: { x: 0.6, y: 7.05, w: 8, h: 0.28, fontSize: 10, color: MUTE, margin: 0, valign: "middle" } } }] });
pres.defineSlideMaster({ title: "Ket luan", background: { color: PALE }, slideNumber: num, objects: head() });

// ---------- tiện ích ----------
let k = 0; const nm = (p) => `${p} ${++k}`;
let section;
const sec = (t) => { section = t; pres.addSection({ title: t }); };
function slide(title, sub, notes, master = "Noi dung") {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(section, { placeholder: "muc" }); s.addText(title, { placeholder: "title" }); s.addText(sub, { placeholder: "sub" });
  s.addNotes(notes); return s;
}
const txt = (s, t, x, y, w, h, o = {}) => s.addText(t, Object.assign({ x, y, w, h, isTextBox: true, margin: 0, fontSize: 14, color: INK, valign: "top", align: "left", objectName: nm("Chữ") }, o));
const card = (s, x, y, w, h, fill = CARD) => s.addShape("roundRect", { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill, width: 0.5 }, objectName: nm("Thẻ") });
const box = (s, t, x, y, w, h, fill, o = {}) => s.addText(t, Object.assign({ shape: "roundRect", rectRadius: 0.1, x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0.5 }, isTextBox: true, fontSize: 14, color: INK, align: "center", valign: "middle", margin: 5, objectName: nm("Khối") }, o));
const arrow = (s, x1, y1, x2, y2, color = MID, o = {}) => s.addShape("line", { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1, line: Object.assign({ color, width: 2, endArrowType: "triangle" }, o), objectName: nm("Đường") });
const ell = (s, x, y, w, h, fill, o = {}) => s.addShape("ellipse", Object.assign({ x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0.5 }, objectName: nm("Gaussian") }, o));
const dot = (s, t, x, y, fill = MID, d = 0.46) => s.addText(String(t), { shape: "ellipse", x, y, w: d, h: d, fill: { color: fill }, isTextBox: true, fontSize: 14, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, objectName: nm("Số") });
const img = (s, f, x, y, w, h, alt) => s.addImage({ path: F(f), x, y, w, h, altText: alt, objectName: nm("Ảnh") });
const cap = (s, t, x, y, w, h = 0.3, o = {}) => txt(s, t, x, y, w, h, Object.assign({ fontSize: 12, color: MUTE, valign: "middle" }, o));
const b = (t, o = {}) => ({ text: t, options: Object.assign({ bold: true }, o) });
const n = (t, o = {}) => ({ text: t, options: o });
const nl = (t, o = {}) => ({ text: t, options: Object.assign({ bold: true, breakLine: true }, o) });
const bul = (a) => a.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1, paraSpaceAfter: 5 } }));
const AR = 506 / 960;
const chart = (o) => Object.assign({
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelColor: H.dk1, valAxisLabelColor: H.accent6, dataLabelColor: H.dk1, legendColor: H.dk1, titleColor: H.dk1,
  catAxisLabelFontSize: 14, valAxisLabelFontSize: 12, dataLabelFontSize: 12, legendFontSize: 14, titleFontSize: 14,
  valGridLine: { color: H.accent3, size: 0.5 }, catGridLine: { style: "none" }, valAxisLineShow: false, showTitle: true, showValue: true, showLegend: true, legendPos: "b",
}, o);
const table = (s, rows, x, y, w, colW, o = {}) => s.addTable(rows.map((r, i) => r.map((c, j) => {
  const c0 = typeof c === "string" ? { text: c } : c;
  return { text: c0.text, options: Object.assign({ fontSize: o.fs || 14, color: INK, valign: "middle", align: j === 0 || o.left ? "left" : "center", margin: [0.04, 0.1, 0.04, 0.1], bold: i === 0, fill: { color: i === 0 ? PASTEL : i % 2 ? WHITE : CARD }, border: [{ type: "solid", pt: 0.5, color: H.accent3 }, { type: "none" }, { type: "solid", pt: 0.5, color: H.accent3 }, { type: "none" }] }, c0.options || {}) };
})), { x, y, w, colW, rowH: o.rowH, autoPage: false, objectName: nm("Bảng") });
const note = (s, runs, y, h, fill = CARD) => { card(s, 0.6, y, 12.13, h, fill); txt(s, runs, 0.85, y, 11.63, h, { fontSize: 15, valign: "middle" }); };

// ==================== 1 ====================
sec("Mở đầu");
{
  const s = pres.addSlide({ masterName: "Bia", sectionTitle: section });
  s.addText("Xử lý mặt đường trong SplatAD", { placeholder: "title" });
  s.addText("Sửa độ sâu và hình học mặt đường gần xe cho 3D Gaussian Splatting", { placeholder: "sub" });
  s.addText([n("Người trình bày: ……………", { breakLine: true }), n("Giảng viên: ……………")], { placeholder: "info" });
  img(s, "mask.jpg", 7.2, 0.62, 5.5, 5.5 * AR, "Ảnh camera trước của scene 084, mặt đường tô xanh");
  img(s, "front_e3_depth.jpg", 7.2, 3.9, 5.5, 5.5 * AR, "Độ sâu render của E3 cùng khung hình");
  s.addNotes("Em xin trình bày đề tài xử lý mặt đường trong SplatAD. Ảnh trên là camera trước của PandaSet scene 084, vùng xanh là mặt đường. Ảnh dưới là độ sâu do mô hình của em render. Câu hỏi của đề tài: ảnh render đẹp thì hình học mặt đường đã đúng chưa? (Tên người trình bày và giảng viên cần điền.)");
}
// ==================== 2 ====================
{
  const s = slide("Tóm tắt: sửa độ sâu mặt đường gần xe", "Độ sâu gần như hết sai, đổi lại chất lượng ảnh giảm nhẹ",
    "Tóm tắt một phút. Vấn đề: ở vùng 0–10 m, 45 đến 77% pixel mặt đường của SplatAD gốc lệch độ sâu hơn 15%. Giải pháp: E2 đặt độ sâu đích D* dựng từ lidar lên tia camera; E3 thêm ràng buộc để Gaussian đường dẹt, đúng hướng, sát mặt đường. Kết quả: tỉ lệ sai còn 0,1 đến 1,1%. Cái giá: PSNR giảm 0,18 dB (E3) và 0,28 dB (E2), LPIPS tăng khoảng 0,02. Tất cả số liệu đo trên frame eval, tức góc nhìn mô hình chưa thấy khi train. Giới hạn: một scene, một seed.");
  [["45–77%", "pixel đường 0–10 m của SplatAD gốc lệch độ sâu hơn 15%", PINK, RED, "Vấn đề"], ["0,1–1,1%", "sau khi dùng E2 hoặc E3, đo trên ba camera trước, trái, phải", PALE, MID, "Kết quả"], ["−0,18 dB", "PSNR của E3 (E2: −0,28 dB); LPIPS tăng khoảng 0,02", CARD, INK, "Cái giá"]].forEach((a, i) => {
    const x = 0.6 + i * 4.14;
    card(s, x, 2.15, 3.85, 3.1, a[2]);
    txt(s, a[4], x + 0.3, 2.35, 3.2, 0.4, { fontSize: 18, bold: true, valign: "middle" });
    txt(s, a[0], x + 0.3, 2.85, 3.4, 1.0, { fontSize: 44, bold: true, color: a[3], valign: "middle" });
    txt(s, a[1], x + 0.3, 4.0, 3.3, 1.1, { fontSize: 16 });
  });
  note(s, [b("Phạm vi: "), n("PandaSet scene 084, 30.001 bước, 5 triệu Gaussian, đo trên frame eval. Mới có 1 scene, 1 seed.")], 5.65, 0.95);
}
// ==================== 3 ====================
sec("Motivation");
{
  const s = slide("Mô phỏng cần ảnh đẹp và hình học đúng", "Cảnh đã tái tạo được dùng lại ở góc nhìn mới, nơi chỉ đúng màu là chưa đủ",
    "Để kiểm thử xe tự lái, người ta tái tạo cảnh thật thành mô hình 3D rồi render lại ở góc nhìn khác. Ở đúng góc camera gốc, chỉ cần màu đúng. Nhưng khi đổi làn, mô phỏng lidar hay đặt xe ảo lên đường thì phải dùng tới hình học. Mặt đường là vùng lớn và sát xe nhất. Em chọn SplatAD vì theo tác giả đây là phương pháp 3DGS đầu tiên render được cả camera lẫn lidar cho cảnh động, thời gian thực.");
  img(s, "mask.jpg", 0.6, 2.1, 5.7, 5.7 * AR, "Mặt đường tô xanh trên ảnh camera trước");
  cap(s, "Mặt đường (xanh) do SegFormer phân đoạn, scene 084", 0.6, 5.15, 5.7);
  [["Đổi làn, đổi góc nhìn", "điểm trên đường phải nằm đúng chỗ"], ["Mô phỏng lidar", "khoảng cách tới mặt đường chính là giá trị đo"], ["Đặt vật thể vào cảnh", "bánh xe phải chạm đúng mặt đường"]].forEach((a, i) => {
    const y = 2.1 + i * 1.13; card(s, 6.75, y, 5.98, 0.95, i % 2 ? CARD : PALE);
    dot(s, i + 1, 6.95, y + 0.245); txt(s, [nl(a[0], { fontSize: 16 }), n(a[1])], 7.6, y, 5.0, 0.95, { valign: "middle" });
  });
  note(s, [b("Câu hỏi của đề tài: "), n("mặt đường trong ảnh trông đẹp, nhưng trong mô hình có nằm đúng chỗ?")], 5.75, 0.95, PASTEL);
}
// ==================== 4 ====================
{
  const s = slide("Ảnh đẹp nhưng độ sâu mặt đường sai", "SplatAD gốc, cùng một khung hình eval: tím = gần, vàng = xa",
    "Đây là SplatAD gốc train đủ 30.001 bước. Hàng trên là ảnh render, hàng dưới là độ sâu cùng góc nhìn. Ảnh gần như thật, nhưng độ sâu có các mảng vàng ngay trên đường, tức mô hình báo xa hơn thực tế nhiều. Vùng 0–10 m: 45,0% pixel đường sai hơn 15% ở camera trước, 76,9% ở camera trái, 65,8% ở camera phải. Các chỉ số ảnh như PSNR không thấy lỗi này.");
  const w = 4.3, h = w * AR;
  [["front", "Camera trước", 0.6], ["left", "Camera trái", 5.1]].forEach((a) => {
    txt(s, a[1], a[2], 1.86, w, 0.3, { bold: true, valign: "middle" });
    img(s, `${a[0]}_base_rgb.jpg`, a[2], 2.2, w, h, `Ảnh render SplatAD gốc, ${a[1]}`);
    img(s, `${a[0]}_base_depth.jpg`, a[2], 4.58, w, h, `Độ sâu SplatAD gốc, ${a[1]}`);
  });
  card(s, 9.7, 2.2, 3.03, 4.65, PINK);
  txt(s, "Pixel đường 0–10 m lệch độ sâu > 15%", 9.95, 2.35, 2.6, 0.75, { fontSize: 15, bold: true });
  [["45,0%", "camera trước"], ["76,9%", "camera trái"], ["65,8%", "camera phải"]].forEach((a, i) => {
    txt(s, a[0], 9.95, 3.2 + i * 1.2, 2.6, 0.7, { fontSize: 36, bold: true, color: RED, valign: "middle" });
    txt(s, a[1], 9.95, 3.87 + i * 1.2, 2.6, 0.3, { valign: "middle" });
  });
}
// ==================== 5 ====================
{
  const s = slide("Vì sao mặt đường bị “rò”", "Tia camera lọt qua lớp đường mờ và lấy màu từ Gaussian phía sau: màu đúng, vị trí sai",
    "Độ sâu render là trung bình có trọng số của các Gaussian trên tia. Lớp đường của bản gốc mờ, độ đục trung vị chỉ 0,22, nên trọng số rơi vào Gaussian dưới đất hoặc ở xa. Ảnh vẫn đúng màu vì chúng cũng được tối ưu theo màu. Bốn nguyên nhân: A, loss độ sâu chỉ có trên tia lidar. B, nhựa đường đều màu nên nhiều cách xếp Gaussian cho cùng một ảnh. C, code khởi tạo rải 300 nghìn điểm ngẫu nhiên trong hộp cảnh, khoảng một nửa nằm dưới đất. D, regularizer của MCMC đẩy độ đục xuống ở mọi nơi.");
  card(s, 0.6, 2.0, 6.8, 4.75, CARD);
  s.addShape("rect", { x: 0.6, y: 4.6, w: 6.8, h: 2.15, fill: { color: PALE }, line: { color: PALE, width: 0.5 }, objectName: "Lòng đất" });
  s.addShape("line", { x: 0.6, y: 4.6, w: 6.8, h: 0, line: { color: INK, width: 2 }, objectName: "Mặt đường" });
  box(s, "camera", 0.85, 2.2, 1.2, 0.5, MID, { color: WHITE, bold: true });
  arrow(s, 2.05, 2.5, 3.9, 4.6, INK, { endArrowType: "none" });
  arrow(s, 3.9, 4.6, 5.1, 5.95, RED, { dashType: "dash" });
  [2.0, 2.7, 3.35, 4.05, 4.75].forEach((x) => ell(s, x, 4.49, 0.62, 0.22, BLUE, { fill: { color: BLUE, transparency: 60 } }));
  [[4.6, 5.75], [5.15, 5.95], [5.55, 5.6]].forEach((p) => ell(s, p[0], p[1], 0.58, 0.34, RED));
  ell(s, 3.8, 4.5, 0.2, 0.2, INK);
  txt(s, "độ sâu đúng D*", 4.05, 4.05, 1.7, 0.32, { bold: true, color: MID });
  txt(s, "mặt đường", 6.0, 4.15, 1.3, 0.3, { align: "right" });
  txt(s, "lớp đường mờ: độ đục trung vị 0,22", 0.85, 4.95, 2.6, 0.6);
  txt(s, "Gaussian phía sau kéo độ sâu ra xa", 0.85, 6.0, 2.6, 0.6, { color: RED, bold: true });
  [["A", "Tia camera thiếu giám sát độ sâu", "loss độ sâu chỉ nằm trên tia lidar"], ["B", "Nhựa đường đều màu", "nhiều cách xếp cho cùng một ảnh"], ["C", "Khởi tạo có điểm dưới đất", "300 nghìn điểm ngẫu nhiên, khoảng một nửa dưới đất"], ["D", "MCMC phạt độ đục ở mọi nơi", "làm lớp đường thành bán trong suốt"]].forEach((a, i) => {
    const y = 2.0 + i * 1.21; card(s, 7.7, y, 5.03, 1.07, i ? CARD : PASTEL);
    dot(s, a[0], 7.9, y + 0.305); txt(s, [nl(a[1], { fontSize: 15 }), n(a[2])], 8.55, y, 4.1, 1.07, { valign: "middle" });
  });
}
// ==================== 6 ====================
sec("Related work");
{
  const s = slide("Từ 3DGS đến SplatAD", "Các bước dẫn tới mô hình nền của đề tài",
    "3DGS, SIGGRAPH 2023, biểu diễn cảnh bằng Gaussian 3D, render thời gian thực, nhưng cho cảnh tĩnh và ảnh camera. NeuRAD, CVPR 2024, là NeRF cho xe tự lái, mô hình hoá cả camera và lidar cùng xe động. 3DGS-MCMC, NeurIPS 2024, thay heuristic thêm và tỉa Gaussian bằng lấy mẫu; cơ chế này có phần phạt độ đục mà em nói ở slide trước. SplatAD, CVPR 2025, đưa mô hình cảm biến sang 3DGS; loss độ sâu của SplatAD đặt trên lidar.");
  [["3DGS", "SIGGRAPH 2023", "Cảnh là các Gaussian 3D, render thời gian thực", "Cảnh tĩnh, chỉ ảnh"], ["NeuRAD", "CVPR 2024", "NeRF cho xe tự lái: camera, lidar và xe động", "Render chậm hơn 3DGS"], ["3DGS-MCMC", "NeurIPS 2024", "Thêm và dời Gaussian bằng lấy mẫu MCMC", "Phạt để bỏ Gaussian thừa"], ["SplatAD", "CVPR 2025", "3DGS render cả camera lẫn lidar, thời gian thực", "Không ràng buộc riêng cho mặt đường"]].forEach((a, i) => {
    const x = 0.6 + i * 3.1; card(s, x, 2.1, 2.75, 3.5, i === 3 ? PASTEL : i % 2 ? CARD : PALE);
    txt(s, a[0], x + 0.22, 2.25, 2.4, 0.5, { fontSize: 20, bold: true, valign: "middle" });
    txt(s, a[1], x + 0.22, 2.75, 2.4, 0.3, { fontSize: 12, color: MUTE, valign: "middle" });
    txt(s, a[2], x + 0.22, 3.2, 2.35, 1.2);
    txt(s, [nl("Cần chú ý", { color: MID }), n(a[3])], x + 0.22, 4.45, 2.35, 1.05);
    if (i < 3) arrow(s, x + 2.79, 3.85, x + 3.06, 3.85);
  });
  note(s, [b("Chỗ còn thiếu: "), n("SplatAD có loss độ sâu và line-of-sight trên tia lidar; tia camera chỉ có loss màu (L1 + SSIM).")], 5.95, 0.85);
}
// ==================== 7 ====================
{
  const s = slide("Ba hướng xử lý hình học mặt đường", "Ép mặt đường phẳng, thêm giám sát độ sâu, hoặc sửa cách tính độ sâu",
    "Em chia công trình liên quan thành ba hướng. Một, prior phẳng: AutoSplat (ICRA 2025) ép Gaussian đường và trời dẹt để đổi làn không méo; HUGSIM (preprint 2024) dùng nhiều mặt phẳng; RoGs (arXiv 2024) đặt Gaussian surfel trên lưới, khởi tạo từ quỹ đạo xe. Hai, độ sâu dày: TCLC-GS (ECCV 2024) lấy từ mesh lidar–camera; D²GS (NeurIPS 2025) dùng độ sâu dự đoán, không cần lidar, và có Road Node ràng buộc hình dạng, pháp tuyến đường. Ba, PGSR (TVCG) tính độ sâu không lệch từ mặt phẳng Gaussian. Điểm đáng chú ý của HUGSIM: chỉ giám sát độ sâu render chưa đủ, vì Gaussian sai hình học vẫn có thể cho bản đồ độ sâu trông đúng. Đó là lý do em có thêm E3.");
  table(s, [["Hướng", "Bài tiêu biểu", "Ý tưởng chính", "Em học được gì"],
    [b("Prior phẳng"), "AutoSplat (ICRA 2025), HUGSIM (2024), RoGs (2024)", "Ép Gaussian đường dẹt, hướng lên; nhiều mặt phẳng hoặc lưới surfel", "Ràng buộc dẹt và pháp tuyến trong E3"],
    [b("Độ sâu dày"), "TCLC-GS (ECCV 2024), D²GS (NeurIPS 2025)", "Độ sâu từ mesh lidar–camera, hoặc từ mạng dự đoán (không cần lidar)", "Đưa độ sâu vào tia camera trong E2"],
    [b("Độ sâu không lệch"), "PGSR (TVCG)", "Độ sâu là giao tia với mặt phẳng Gaussian, kèm pháp tuyến", "Công cụ chẩn đoán; chưa dùng khi train"]],
  0.6, 2.1, 12.13, [1.9, 3.5, 3.9, 2.83], { left: true, fs: 15, rowH: [0.5, 0.95, 0.95, 0.95] });
  note(s, [b("HUGSIM nhận xét: "), n("chỉ giám sát độ sâu render là chưa đủ, vì Gaussian sai hình học vẫn cho bản đồ độ sâu trông đúng. Vì vậy em sửa cả độ sâu (E2) lẫn Gaussian (E3).")], 5.75, 1.0, PASTEL);
}
// ==================== 8 ====================
{
  const s = slide("Khoảng trống em nhắm tới", "Mặt đường sát xe, trong mô hình render cả camera lẫn lidar",
    "Bảng này so theo ba tiêu chí. Dấu chấm là có; gạch là không có hoặc em không thấy trong bài. SplatAD render lidar nhưng không ràng buộc đường và không giám sát độ sâu trên tia camera. Các bài khác có một hoặc hai tiêu chí đầu, nhưng em không thấy phần render lidar. RoGs có thể dùng lidar để giám sát độ cao, là tuỳ chọn. Với phương pháp của em, phần lidar của SplatAD được giữ nguyên nhưng em chưa đo lại. Nhận xét chỉ dựa trên các bài em đọc.");
  const Y = () => ({ text: "●", options: { color: MID, fontSize: 18 } }), N = () => ({ text: "–", options: { color: MUTE } }), f = (o = {}) => Object.assign({ fill: { color: PALE }, bold: true }, o);
  table(s, [["Phương pháp", "Ràng buộc hình học đường", "Độ sâu dày trên tia camera", "Render lidar"],
    ["SplatAD", N(), N(), Y()], ["AutoSplat", Y(), N(), N()], ["HUGSIM", Y(), N(), N()], ["RoGs", Y(), "độ cao lidar (tuỳ chọn)", N()], ["TCLC-GS", N(), Y(), N()], ["D²GS", Y(), Y(), N()],
    [{ text: "Của em (E2, E3)", options: f() }, { text: "● (E3)", options: f() }, { text: "●", options: f({ color: MID, fontSize: 18 }) }, { text: "giữ nguyên, chưa đo", options: f() }]],
  0.6, 2.05, 8.0, [2.2, 2.1, 2.1, 1.6], { rowH: [0.65, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.6] });
  cap(s, "● có     – không có, hoặc em không thấy trong bài", 0.6, 6.45, 8.0);
  card(s, 8.95, 2.05, 3.78, 4.7, CARD);
  txt(s, "Vì sao sát xe khó?", 9.2, 2.2, 3.3, 0.45, { fontSize: 18, bold: true });
  txt(s, bul(["Các vòng quét lidar cách xa nhau, phần lớn pixel đường không có điểm đo", "Camera nhìn mặt đường rất xiên", "Chỉ số ảnh không phát hiện được lỗi"]), 9.2, 2.75, 3.35, 2.1, { fontSize: 14 });
  img(s, "heightmap.png", 9.2, 5.0, 3.28, 3.28 * 215 / 562, "Bản đồ độ cao mặt đất");
  cap(s, "Bản đồ độ cao gộp từ nhiều frame", 9.2, 6.32, 3.3);
}
// ==================== 9 ====================
sec("Giải pháp đề xuất");
{
  const s = slide("Hai bước: sửa độ sâu, rồi làm phẳng", "Gắn vào quá trình train, không sửa mã nguồn SplatAD, checkpoint giữ nguyên định dạng",
    "Từ ảnh camera em lấy mặt nạ đường bằng SegFormer. Từ lidar của frame train em dựng bản đồ độ cao ô 0,5 m. Cho tia camera cắt bản đồ này ta có D*, độ sâu đích cho pixel đường, kể cả nơi lidar không quét tới ở frame đó vì bản đồ gộp từ nhiều frame. E2 dùng D* để giám sát độ sâu trên tia camera, bỏ điểm khởi tạo dưới đất và không phạt độ đục lớp sát đất. E3 giữ nguyên E2, thêm ràng buộc lên chính Gaussian mặt đường.");
  box(s, [b("Ảnh 6 camera")], 0.6, 2.35, 2.1, 0.9, PALE, { fontSize: 15 }); box(s, [b("Lidar (frame train)")], 0.6, 4.35, 2.1, 0.9, PALE, { fontSize: 15 });
  arrow(s, 2.75, 2.8, 3.2, 2.8); arrow(s, 2.75, 4.8, 3.2, 4.8);
  box(s, [nl("Mặt nạ đường"), n("SegFormer")], 3.25, 2.3, 2.2, 1.0, CARD); box(s, [nl("Bản đồ độ cao"), n("ô 0,5 m")], 3.25, 4.3, 2.2, 1.0, CARD);
  arrow(s, 5.5, 2.9, 6.05, 3.5); arrow(s, 5.5, 4.7, 6.05, 4.1);
  box(s, [nl("D*", { fontSize: 28 }), n("độ sâu đích trên tia camera")], 6.1, 3.05, 2.05, 1.5, PASTEL);
  arrow(s, 8.2, 3.5, 8.75, 3.0);
  card(s, 8.8, 2.05, 3.93, 1.95, PALE);
  txt(s, "E2: sửa độ sâu", 9.05, 2.15, 3.5, 0.4, { fontSize: 18, bold: true, valign: "middle" });
  txt(s, bul(["loss log độ sâu với D*", "bỏ điểm khởi tạo dưới đất", "không phạt độ đục sát đất"]), 9.05, 2.6, 3.6, 1.3, { fontSize: 15 });
  arrow(s, 10.76, 4.03, 10.76, 4.32);
  card(s, 8.8, 4.35, 3.93, 1.6, PASTEL);
  txt(s, "E3 = E2 + prior bề mặt", 9.05, 4.45, 3.6, 0.4, { fontSize: 18, bold: true, valign: "middle" });
  txt(s, bul(["dẹt, đúng pháp tuyến, neo mềm", "điểm giả ở ô chưa có lidar"]), 9.05, 4.9, 3.6, 0.95, { fontSize: 15 });
  note(s, [b("Không đổi: "), n("5 triệu Gaussian, tốc độ render 34–35 FPS như bản gốc. Thay đổi chỉ tác động lúc train.")], 6.2, 0.6);
}
// ==================== 10 ====================
{
  const s = slide("E2: độ sâu đích D* cho mặt đường", "Phạt độ lệch giữa độ sâu render (ED) và điểm tia camera cắt bản đồ độ cao",
    "D* là điểm tia camera cắt bản đồ độ cao dựng từ lidar train. ED là độ sâu kỳ vọng render. Loss là trung bình trị tuyệt đối của log ED trừ log D*, trọng số 0,1, bật từ bước 1.000 và tăng dần tới bước 2.000. Dùng log để sai số tương đối ở gần và ở xa được coi như nhau. Loss này phạt trọng số rơi ra sau mặt đường. Hai thay đổi đi kèm: bỏ 139.060 điểm khởi tạo nằm sâu hơn 0,5 m dưới đất, và không phạt độ đục cho Gaussian cách mặt đất không quá 0,3 m. So với điểm lidar thật, D* (bản eval) lệch tương đối trung vị 0,3 đến 1,4%.");
  card(s, 0.6, 2.05, 6.6, 4.7, CARD);
  [5.12, 5.08, 5.1, 5.16, 5.18, 5.1, 5.0, 4.98, 5.02, 5.0, 5.04].forEach((y, i) => s.addShape("rect", { x: 0.6 + i * 0.6, y, w: 0.6, h: 6.75 - y, fill: { color: i % 2 ? PALE : PASTEL }, line: { color: WHITE, width: 0.5 }, objectName: nm("Ô độ cao") }));
  box(s, "camera", 0.85, 2.3, 1.2, 0.5, MID, { color: WHITE, bold: true });
  arrow(s, 2.05, 2.6, 4.4, 5.01, INK, { endArrowType: "none" }); arrow(s, 4.4, 5.01, 5.25, 5.88, RED, { dashType: "dash" });
  ell(s, 4.3, 4.91, 0.2, 0.2, INK); ell(s, 5.2, 5.83, 0.2, 0.2, RED);
  txt(s, "D*: tia cắt bản đồ", 4.65, 4.5, 2.4, 0.35, { bold: true });
  txt(s, "ED", 5.55, 5.75, 1.2, 0.35, { bold: true, color: RED, fontSize: 16 });
  txt(s, "bản đồ độ cao, ô 0,5 m", 0.85, 6.25, 3.0, 0.35, { bold: true });
  box(s, [b("L = 0,1 · mean | log ED − log D* |", { fontSize: 16 })], 2.9, 2.25, 4.1, 0.65, WHITE);
  [["Loss độ sâu log", "bật từ bước 1.000, đủ trọng số ở bước 2.000; phạt phần tia rơi ra sau mặt đường"], ["Bỏ 139.060 điểm khởi tạo", "các điểm ngẫu nhiên nằm sâu hơn 0,5 m dưới mặt đất"], ["Không phạt độ đục sát đất", "Gaussian cách mặt đất ≤ 0,3 m được phép đục hẳn"]].forEach((a, i) => {
    const y = 2.05 + i * 1.62; card(s, 7.5, y, 5.23, 1.46, i ? CARD : PASTEL);
    dot(s, i + 1, 7.72, y + 0.5); txt(s, [nl(a[0], { fontSize: 17 }), n(a[1])], 8.42, y, 4.15, 1.46, { valign: "middle" });
  });
}
// ==================== 11 ====================
{
  const s = slide("E3: Gaussian dẹt, đúng hướng, sát đường", "Giữ nguyên E2, thêm bốn thành phần cho Gaussian tĩnh trên ô đường",
    "E3 áp lên Gaussian mặt đường: Gaussian tĩnh nằm trên ô đường và cách mặt đất không quá 0,3 m. Ba loss, mỗi loss trọng số 0,1: dẹt, ép trục mỏng nhất không quá 3 mm; pháp tuyến, hướng trục mỏng theo pháp tuyến đường; neo mềm, Huber 3 cm kéo về mặt đường theo phương pháp tuyến, vẫn cho trượt trong mặt đường. Thành phần thứ tư là điểm giả: ô đường chưa có lidar được rải 4 điểm. Scene này có 23.610 ô đường, 97,1% đã có lidar nên chỉ cần 2.694 điểm giả.");
  [["Dẹt", "trục mỏng nhất ≤ 3 mm"], ["Pháp tuyến", "song song mặt đường"], ["Neo mềm", "Huber 3 cm về mặt đường"]].forEach((a, i) => {
    const x = 0.6 + i * 4.14; card(s, x, 2.05, 3.85, 3.3, i === 1 ? PALE : CARD);
    txt(s, a[0], x + 0.3, 2.17, 3.2, 0.42, { fontSize: 20, bold: true, valign: "middle" });
    [3.05, 4.4].forEach((y) => s.addShape("line", { x: x + 0.3, y, w: 3.25, h: 0, line: { color: MID, width: 1 }, objectName: nm("Mặt đường") }));
    [0, 1, 2, 3].forEach((j) => {
      const cx = x + 0.72 + j * 0.8;
      if (i === 0) ell(s, cx - 0.27, 2.78, 0.54, 0.54, RED);
      if (i === 1) ell(s, cx - 0.33, 2.97, 0.66, 0.16, RED, { rotate: [60, 305, 75, 320][j] });
      if (i === 2) ell(s, cx - 0.33, 3.05 + [-0.22, 0.12, -0.3, 0.2][j] - 0.07, 0.66, 0.14, RED);
      ell(s, cx - 0.35, 4.34, 0.7, 0.12, MID);
    });
    arrow(s, x + 1.92, 3.5, x + 1.92, 4.1);
    txt(s, a[1], x + 0.3, 4.75, 3.3, 0.4, { fontSize: 16, valign: "middle" });
  });
  [["23.610", "ô đường trên 5.902 m²"], ["97,1%", "ô đã có lidar"], ["2.694", "điểm giả cho ô còn lại"]].forEach((a, i) => {
    const x = 0.6 + i * 4.14; card(s, x, 5.65, 3.85, 1.1, PASTEL);
    txt(s, a[0], x + 0.3, 5.65, 1.65, 1.1, { fontSize: 24, bold: true, valign: "middle" }); txt(s, a[1], x + 2.0, 5.65, 1.75, 1.1, { valign: "middle" });
  });
}
// ==================== 12 ====================
sec("Kết quả");
{
  const s = slide("Lỗi độ sâu 0–10 m gần như biến mất", "Từ 45–77% pixel đường sai xuống 0,1–1,1%, đo trên frame eval",
    "Biểu đồ là tỉ lệ pixel mặt đường 0–10 m lệch độ sâu hơn 15% so với D* dựng từ lidar của frame eval. Camera trước 45,0% còn 0,2 và 0,3%; camera trái 76,9% còn 0,2 và 0,1%; camera phải 65,8% còn 1,1 và 0,3%. Mảng sáng, tức báo xa từ 1,5 lần trở lên, về 0% ở cả ba camera. Ảnh bên phải cùng khung hình: D*, bản gốc, E2, E3; D* chỉ có trên pixel đường. Chú ý: ở camera phải 10–40 m còn 5–9% sai, gần như bằng nhau ở các bản sửa; có thể do vật che, chưa kiểm chứng.");
  const cats = ["Trước", "Trái", "Phải"];
  s.addChart("bar", [{ name: "SplatAD gốc", labels: cats, values: [45.0, 76.9, 65.8] }, { name: "E2", labels: cats, values: [0.2, 0.2, 1.1] }, { name: "E3", labels: cats, values: [0.3, 0.1, 0.3] }],
    chart({ x: 0.6, y: 1.95, w: 5.9, h: 4.85, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [RED, BLUE, MID], title: "Pixel đường lệch độ sâu > 15% (%)", dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, altText: "Biểu đồ cột tỉ lệ pixel sai theo camera", objectName: "Biểu đồ độ sâu" }));
  const w = 2.9, h = w * AR;
  [["front_gt_depth.jpg", "D* (lidar eval)", 0, 0], ["front_base_depth.jpg", "SplatAD gốc", 1, 0], ["front_e2_depth.jpg", "E2", 0, 1], ["front_e3_depth.jpg", "E3", 1, 1]].forEach((a) => {
    const x = 6.8 + a[2] * 3.03, y = 2.0 + a[3] * 2.15;
    txt(s, a[1], x, y, w, 0.3, { bold: true, valign: "middle", color: a[1] === "SplatAD gốc" ? RED : INK });
    img(s, a[0], x, y + 0.34, w, h, `Độ sâu ${a[1]}, camera trước`);
  });
  cap(s, "Độ sâu camera trước: tím = gần, vàng = xa", 6.8, 6.35, 5.9);
}
// ==================== 13 ====================
{
  const s = slide("Dịch làn 3 m: sai 65,4% còn 4,4–6,5%", "Hình học đúng giúp giữ độ sâu ở góc nhìn xa quỹ đạo gốc",
    "Biểu đồ là tỉ lệ pixel đường 1–30 m sai hơn 15% khi dịch camera sang làn bên 0 đến 3 m, gộp ba camera, chỉ tính Gaussian tĩnh. Bản gốc 59,0% lên 65,4%. E2 từ 1,3% lên 6,5%, E3 từ 1,2% lên 4,4%. Theo camera ở 3 m: E3 tốt hơn E2 ở camera trước (0,5 so với 2,7%) và trái (3,4 so với 8,3%), nhưng kém hơn chút ở camera phải (9,2 so với 8,5%). Ảnh bên phải là render khi dịch làn 2 m. Nhìn ảnh khó thấy khác biệt, đúng với nhận xét ban đầu: ảnh không cho thấy lỗi hình học.");
  const cats = ["0 m", "1 m", "2 m", "3 m"];
  s.addChart("line", [{ name: "SplatAD gốc", labels: cats, values: [59.0, 60.7, 63.4, 65.4] }, { name: "E2", labels: cats, values: [1.3, 2.5, 3.9, 6.5] }, { name: "E3", labels: cats, values: [1.2, 2.0, 2.8, 4.4] }],
    chart({ x: 0.6, y: 1.95, w: 6.4, h: 3.95, chartColors: [RED, BLUE, MID], lineSize: 3, lineDataSymbolSize: 8, title: "Pixel đường 1–30 m lệch độ sâu > 15% (%)", showValue: false, valAxisMinVal: 0, valAxisMaxVal: 80, valAxisMajorUnit: 20, altText: "Biểu đồ đường theo mức dịch làn", objectName: "Biểu đồ dịch làn" }));
  table(s, [["Dịch 3 m", "Gốc", "E2", "E3"], ["Trước", "45,3%", "2,7%", b("0,5%")], ["Trái", "92,7%", "8,3%", b("3,4%")], ["Phải", "58,4%", b("8,5%"), "9,2%"], [b("Gộp"), "65,4%", "6,5%", b("4,4%")]], 7.4, 2.05, 5.33, [1.5, 1.28, 1.28, 1.27], { rowH: [0.42, 0.38, 0.38, 0.38, 0.38] });
  const w = 2.57, h = w * AR;
  [["front_base_shift.jpg", "Gốc, dịch 2 m", 7.4], ["front_e3_shift.jpg", "E3, dịch 2 m", 10.16]].forEach((a) => { txt(s, a[1], a[2], 4.2, w, 0.3, { bold: true, valign: "middle" }); img(s, a[0], a[2], 4.54, w, h, a[1]); });
  note(s, [b("Nhìn ảnh thì hai bản gần như giống nhau. "), n("Phép đo độ sâu mới cho thấy khác biệt. E3 hơn E2 ở trước và trái.")], 6.12, 0.7);
}
// ==================== 14 ====================
{
  const s = slide("Cái giá: chất lượng ảnh giảm nhẹ", "Giảm nhỏ nhưng nhất quán, chủ yếu nằm ngoài mặt đường",
    "Bảng trên mọi ảnh eval của sáu camera. PSNR giảm 0,28 dB ở E2 và 0,18 dB ở E3. SSIM giảm khoảng 0,010 và 0,006. LPIPS tăng 0,019 và 0,025. FID dịch làn 3 m của E3 thấp hơn gốc 3,3 điểm, nhưng vài điểm FID trên một scene có thể là nhiễu. FID dịch và xoay actor tăng 2 đến 3,7 điểm. So cặp theo frame trên clip nửa độ phân giải: E3 kém gốc 0,23 dB toàn ảnh, vùng đường chênh 0,00 dB. Tiêu chí đặt trước là PSNR camera trước không giảm quá 0,3 dB: E3 đạt (−0,24), E2 không đạt (−0,36). Train chậm thêm khoảng 7 đến 12% (ước chừng), tốc độ render không đổi.");
  const r = (t) => ({ text: t, options: { color: RED, bold: true } });
  table(s, [["Chỉ số (6 camera, eval)", "SplatAD gốc", "E2", "E3"], ["PSNR ↑ (dB)", b("24,17"), r("23,89"), "23,99"], ["SSIM ↑", b("0,699"), r("0,690"), "0,694"], ["LPIPS ↓", b("0,262"), "0,281", r("0,287")], ["FID dịch làn 2 m ↓", "82,8", r("85,0"), b("82,5")], ["FID dịch làn 3 m ↓", r("101,9"), "101,0", b("98,6")], ["FID dịch actor ↓", b("68,7"), "70,7", r("72,1")], ["FID xoay actor ↓", b("73,0"), r("76,7"), "76,1"], ["Tốc độ render ↑ (FPS)", "34,6", r("33,8"), b("35,0")]],
    0.6, 2.05, 7.5, [3.0, 1.6, 1.45, 1.45], { fs: 15, rowH: [0.48, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46] });
  cap(s, "Xanh đậm: tốt nhất trong hàng. Đỏ: kém nhất trong hàng.", 0.6, 6.4, 7.5);
  [["0,00 dB", "E3 so với gốc ở vùng đường (so cặp theo frame)", PALE], ["−0,24 dB", "E3, camera trước: đạt ngưỡng −0,3. E2 là −0,36: không đạt", PALE], ["≈ +0,02", "LPIPS: E2 +0,019, E3 +0,025, vượt ngưỡng +0,01", PINK]].forEach((a, i) => {
    const y = 2.05 + i * 1.6; card(s, 8.45, y, 4.28, 1.42, a[2]);
    txt(s, a[0], 8.68, y + 0.08, 3.9, 0.65, { fontSize: 28, bold: true, valign: "middle", color: i === 2 ? RED : INK }); txt(s, a[1], 8.68, y + 0.73, 3.9, 0.62);
  });
}
// ==================== 15 ====================
{
  const s = slide("Thành phần nào thật sự cần?", "Loss độ sâu là quyết định; dẹt và pháp tuyến sửa được hướng bề mặt",
    "Hai ablation. Thứ nhất, e3_nd là E3 bỏ loss độ sâu: 91 đến 96% pixel 0–10 m sai, tệ hơn cả bản gốc, dù từng Gaussian vẫn rất dẹt và đúng hướng. Vậy prior bề mặt không thay được giám sát độ sâu. Thứ hai, e2nf là E2 thêm đúng hai loss pháp tuyến và dẹt: lệch pháp tuyến của bề mặt render từ 52,9 độ còn 5,4 độ, ngang E3 là 5,9 độ. Điểm giả và neo chưa chứng minh được là cần ở góc nhìn gốc; chỉ thấy lợi ở camera phải khi dịch 3 m, 9,2% so với 16,9%. Lưu ý hai con số: 1,2 độ của E3 là của từng Gaussian, còn 5,9 độ là của bề mặt render.");
  const w = 2.9, h = w * 470 / 960;
  txt(s, "Độ sâu camera trước", 0.6, 1.95, 6.0, 0.32, { fontSize: 16, bold: true, valign: "middle" });
  [["diag_e3_nd.jpg", "E3 bỏ loss độ sâu: 95,6% sai", 0.6, RED], ["diag_e3.jpg", "E3 đủ: 0,3% sai", 3.65, INK]].forEach((a) => { img(s, a[0], a[2], 2.4, w, h, a[1]); txt(s, a[1], a[2], 2.4 + h + 0.06, w, 0.55, { bold: true, color: a[3] }); });
  card(s, 0.6, 4.65, 5.95, 2.1, CARD);
  txt(s, bul(["Bỏ loss độ sâu: 91–96% pixel sai, tệ hơn cả bản gốc", "E2nf = E2 + dẹt + pháp tuyến, không điểm giả và neo", "Điểm giả + neo: chỉ thấy lợi ở camera phải khi dịch 3 m (9,2% so với 16,9%)"]), 0.85, 4.65, 5.5, 2.1, { valign: "middle" });
  s.addChart("bar", [{ name: "Lệch pháp tuyến", labels: ["Gốc", "E2", "E2nf", "E3"], values: [62.2, 52.9, 5.4, 5.9] }],
    chart({ x: 6.95, y: 1.9, w: 5.78, h: 4.4, barDir: "col", barGapWidthPct: 55, chartColors: [H.accent4, H.accent1, H.accent2, H.dk2], showLegend: false, title: "Lệch pháp tuyến bề mặt render, trung vị (độ)", dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 80, valAxisMajorUnit: 20, altText: "Biểu đồ cột lệch pháp tuyến", objectName: "Biểu đồ pháp tuyến" }));
  cap(s, "Đường 1–30 m, không dịch làn. Từng Gaussian: gốc 61,4°, E3 1,2°.", 6.95, 6.35, 5.78);
}
// ==================== 16 ====================
sec("Hạn chế và hướng giải quyết");
{
  const s = slide("Hạn chế và hướng giải quyết", "Mỗi hạn chế kèm bằng chứng, cách xử lý và trạng thái hiện tại",
    "Năm hạn chế chính. Một: một scene, một seed, nên các chênh lệch nhỏ chưa khẳng định được. Hai: ảnh kém đi; số Gaussian sát đất tăng từ 1,75 lên khoảng 3,2 triệu trong khi tổng bị chặn ở 5 triệu, nên em nghi việc miễn phạt độ đục quá rộng đã hút Gaussian khỏi cây, nhà, xe; đây là giả thuyết, chưa kiểm chứng bằng train. Ba: mặt đường còn rò; phần trọng số tia nằm sau mặt đường ước lượng từ checkpoint là 0,3 và 1,1% ở E2, 1,7 và 3,2% ở E3, bản gốc 11,5 và 17,3%. Bốn: chưa đo lidar. Năm: D* dùng để đánh giá dựng cùng kiểu với tín hiệu train, tuy lấy từ lidar khác. Mã cho các phép đo và các run mới đã có, chưa chạy; phạt trực tiếp phần rò và nhiều scene mới là đề xuất.");
  const ok = () => ({ text: "Có mã, chưa chạy", options: { color: MID, bold: true } }), pr = () => ({ text: "Mới đề xuất", options: { color: RED, bold: true } });
  table(s, [["Hạn chế", "Bằng chứng", "Hướng giải quyết", "Trạng thái"],
    [b("1 scene, 1 seed"), "Mọi số đều từ scene 084", "Thêm seed 43; thêm scene PandaSet", { text: "Seed: có mã, chưa chạy. Scene: đề xuất", options: { color: MID, bold: true } }],
    [b("Ảnh kém đi"), "LPIPS +0,02; Gaussian sát đất 1,75 → 3,2 triệu", "Chỉ miễn phạt độ đục trên ô đường", ok()],
    [b("Đường còn rò"), "Trọng số sau mặt đường: E2 0,3–1,1%, E3 1,7–3,2%", "Phạt trực tiếp trọng số nằm sau mặt đường", pr()],
    [b("Chưa đo lidar"), "Bước eval tắt phần render lidar", "Bật render lidar khi eval", ok()],
    [b("Thước đo D*"), "Dựng cùng cách với tín hiệu train", "So với điểm lidar eval thật", ok()]],
  0.6, 2.05, 12.13, [2.1, 4.0, 3.63, 2.4], { left: true, fs: 14, rowH: [0.48, 0.74, 0.74, 0.74, 0.74, 0.74] });
  cap(s, "Độ rò là ước lượng từ checkpoint (camera trước – camera bên); bản gốc 11,5–17,3%. Nguyên nhân ảnh kém đi là giả thuyết, chưa kiểm chứng bằng train.", 0.6, 6.42, 12.13, 0.45);
}
// ==================== 17 ====================
sec("Kết luận");
{
  const s = slide("Đúng màu chưa phải là đúng hình học", "Kết luận: cần giám sát độ sâu trên tia camera, rồi mới tới prior bề mặt",
    "Ba kết luận. Một: độ sâu mặt đường gần xe của SplatAD sai nặng do lớp đường bị rò, và chỉ số ảnh không phát hiện được. Hai: giám sát D* trên tia camera sửa gần hết lỗi, từ 45–77% còn 0,1–1,1%, đổi lại khoảng 0,2 đến 0,3 dB PSNR. Ba: loss dẹt và pháp tuyến sửa được hướng bề mặt, nhưng prior bề mặt chỉ có ích khi đi cùng loss độ sâu. Bước tiếp theo: đo lidar và kiểm chứng giả thuyết hút Gaussian, rồi mở rộng thêm seed và scene. Em xin cảm ơn và mong nhận câu hỏi.", "Ket luan");
  [["1", "Phát hiện", "Mặt đường gần xe bị rò; các chỉ số ảnh không thấy lỗi này"], ["2", "Sửa được", "Giám sát D* đưa pixel sai từ 45–77% còn 0,1–1,1%, đổi 0,2–0,3 dB PSNR"], ["3", "Phẳng hơn", "Dẹt + pháp tuyến: lệch bề mặt 52,9° còn 5,4°, chỉ có ích khi đi cùng loss độ sâu"]].forEach((a, i) => {
    const x = 0.6 + i * 4.14; card(s, x, 2.15, 3.85, 2.75, WHITE);
    dot(s, a[0], x + 0.3, 2.4, MID, 0.55); txt(s, a[1], x + 1.0, 2.4, 2.7, 0.55, { fontSize: 22, bold: true, valign: "middle" });
    txt(s, a[2], x + 0.3, 3.2, 3.3, 1.6, { fontSize: 18 });
  });
  card(s, 0.6, 5.25, 12.13, 1.45, PASTEL);
  txt(s, "Bước tiếp theo", 0.9, 5.25, 2.6, 1.45, { fontSize: 20, bold: true, valign: "middle" });
  txt(s, bul(["Đo lidar và so độ sâu với điểm lidar thật", "Thử chỉ miễn phạt độ đục trên ô đường, rồi thêm seed và scene"]), 3.6, 5.25, 8.9, 1.45, { fontSize: 16, valign: "middle" });
}
// ==================== P1 ====================
sec("Phụ lục");
{
  const s = slide("Phụ lục: bảng đầy đủ năm mô hình", "Scene 084, frame eval; in đậm là tốt nhất trong hàng",
    "Bảng dự phòng khi được hỏi. E2nf là E2 thêm loss dẹt và pháp tuyến. E3_nd là E3 bỏ loss độ sâu. Nguồn: compare.md và flatness.md.");
  const R = [["Chỉ số", "Gốc", "E2", "E2nf", "E3", "E3_nd"],
    ["Sai > 15%, 0–10 m, trước (%)", "45,0", "0,2", "*0,1", "0,3", "95,6"], ["Sai > 15%, 0–10 m, trái (%)", "76,9", "0,2", "*0,1", "*0,1", "91,1"], ["Sai > 15%, 0–10 m, phải (%)", "65,8", "1,1", "*0,3", "*0,3", "96,2"],
    ["Sai > 15%, dịch 3 m, 1–30 m (%)", "65,4", "6,5", "7,0", "*4,4", "91,6"], ["Lệch pháp tuyến bề mặt (°)", "62,2", "52,9", "*5,4", "5,9", "8,0"], ["Lồi lõm giữa 2 pixel (cm)", "8,51", "0,45", "*0,44", "0,61", "90,53"],
    ["PSNR ↑ (dB)", "*24,17", "23,89", "23,95", "23,99", "24,00"], ["LPIPS ↓", "*0,262", "0,281", "0,287", "0,287", "0,282"], ["FID dịch làn 3 m ↓", "101,9", "101,0", "98,8", "*98,6", "101,6"]];
  table(s, R.map((r) => r.map((c) => c[0] === "*" ? b(c.slice(1), { fill: { color: PALE } }) : c)), 0.6, 2.0, 12.13, [4.63, 1.5, 1.5, 1.5, 1.5, 1.5], { fs: 15, rowH: 0.46 });
}
// ==================== P2 ====================
{
  const s = slide("Phụ lục: điều kiện train và đánh giá", "Cùng điều kiện cho cả năm mô hình, theo thiết lập mặc định của code SplatAD",
    "Đánh giá là tổng hợp góc nhìn mới: mỗi cảm biến lấy một nửa số frame, rải đều theo thời gian, để train; nửa còn lại để eval. Độ sâu chuẩn khi eval dựng chỉ từ lidar của frame eval.");
  table(s, [["Mục", "Thiết lập"], [b("Dữ liệu"), "PandaSet scene 084, khoảng 8 giây, 6 camera và lidar 360°"], [b("Chia dữ liệu"), "50% frame train, 50% frame eval, rải đều theo thời gian (tổng hợp góc nhìn mới)"], [b("Train"), "30.001 bước, MCMC, tối đa 5 triệu Gaussian (cả 5 mô hình chạm trần), 1 seed"], [b("Phần cứng"), "RTX 6000 Ada 48 GB, mỗi mô hình một GPU"], [b("Độ sâu chuẩn D*"), "Tia camera cắt bản đồ độ cao dựng từ lidar frame eval; lệch lidar thật trung vị 0,3–1,4%"], [b("Phạm vi đo"), "Độ sâu: camera trước, trái, phải. Ảnh và FID: 6 camera. Lidar: chưa đo"]],
    0.6, 2.05, 12.13, [2.6, 9.53], { left: true, fs: 15, rowH: 0.6 });
}
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("OK", OUT); })();
