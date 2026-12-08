"""Slide 11, thẻ 2: thay hình 'cột ô + xe + vạch p10' bằng hình tạo lưới ô 0,5 m nhìn từ trên xuống.
In ra danh sách op Canva (JSON) vào canva_results/p11_card2.json."""
import json, random
PID = "PBD0jzTJxcFpY93t"; L, T = 549, 394; W, H = 365, 140
X0, Y0, C, NC, NR = 42, 24, 28, 10, 4
X1, Y1 = X0 + C*NC, Y0 + C*NR
HC, HR = 6, 1  # ô được tô
def rect(x, y, w, h): return f"M{x:.1f} {y:.1f}L{x+w:.1f} {y:.1f}L{x+w:.1f} {y+h:.1f}L{x:.1f} {y+h:.1f}Z"
def circ(cx, cy, r): return f"M{cx-r:.1f} {cy:.1f}A{r} {r} 0 1 0 {cx+r:.1f} {cy:.1f}A{r} {r} 0 1 0 {cx-r:.1f} {cy:.1f}Z"
def shape(path, color, **k):
    return dict(type="insert_shape", page_id=PID, top=T, left=L, width=W, height=H, path=path,
                view_box_width=W, view_box_height=H, color=color, **k)
ops = []
ops.append(shape(rect(X0, Y0, X1-X0, Y1-Y0), "#eef4fb"))
hx, hy = X0+HC*C, Y0+HR*C
ops.append(shape(rect(hx, hy, C, C), "#f6d5cc"))
lw = 1.4
grid = "".join(rect(X0+i*C-lw/2, Y0, lw, Y1-Y0) for i in range(NC+1)) + \
       "".join(rect(X0, Y0+j*C-lw/2, X1-X0, lw) for j in range(NR+1))
ops.append(shape(grid, "#8fb3e3"))
ops.append(shape(rect(hx-1, hy-1, C+2, 2.4)+rect(hx-1, hy+C-1.4, C+2, 2.4)+rect(hx-1, hy-1, 2.4, C+2)+rect(hx+C-1.4, hy-1, 2.4, C+2), "#c8553d"))
random.seed(3)
pts = [(random.uniform(X0+3, X1-3), random.uniform(Y0+3, Y1-3)) for _ in range(46)]
pts += [(hx+6, hy+8), (hx+19, hy+12), (hx+11, hy+21), (hx+22, hy+22)]
ops.append(shape("".join(circ(x, y, 2.6) for x, y in pts), "#245095"))
# vạch kích thước phía trên ô tô
by = 13
ops.append(shape(rect(hx, by-1, C, 2)+rect(hx-1, by-5, 2, 9)+rect(hx+C-1, by-5, 2, 9), "#c8553d"))
ops.append(dict(type="add_text", page_id=PID, text="0,5 m", top=T-4, left=L+hx+C+4, width=60))
json.dump(ops, open("canva_results/p11_card2.json", "w", encoding="utf-8"), ensure_ascii=False)
print(json.dumps(ops, ensure_ascii=False))
