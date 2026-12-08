"""Xem trước cục bộ: ghép <page>_shapes.json + <page>_texts.json (+ extra.json) thành HTML 1920x1080.
Cách dùng: python preview_canva_ops.py <dir> <page> [<extra_json>]
extra_json: list {"kind":"text"/"img", ...} cho chữ/ảnh có sẵn trên slide.
"""
import json, sys, html
d, key = sys.argv[1], sys.argv[2]
ops = json.load(open(f"{d}/{key}_shapes.json", encoding="utf-8"))
texts = json.load(open(f"{d}/{key}_texts.json", encoding="utf-8"))
extra = json.load(open(sys.argv[3], encoding="utf-8")) if len(sys.argv) > 3 else []
out = ['<html><body style="margin:0"><div style="position:relative;width:1920px;height:1080px;background:#e0eefa;overflow:hidden;font-family:Inter,Segoe UI,Arial">',
       '<div style="position:absolute;left:0;top:0;width:1920px;height:108px;background:#0f3460"></div>']
for o in ops:
    st = f'stroke="{o["stroke_color"]}" stroke-width="{o["stroke_weight"]}"' if "stroke_color" in o else ""
    op = o.get("opacity", 1)
    out.append(f'<svg style="position:absolute;left:{o["left"]}px;top:{o["top"]}px;overflow:visible" width="{o["width"]}" height="{o["height"]}" viewBox="0 0 {o["view_box_width"]} {o["view_box_height"]}"><path d="{o["path"]}" fill="{o["color"]}" fill-opacity="{op}" {st}/></svg>')
for e in extra:
    if e["kind"] == "img":
        out.append(f'<img src="{e["src"]}" style="position:absolute;left:{e["left"]}px;top:{e["top"]}px;width:{e["width"]}px;height:{e["height"]}px">')
for t in texts + [e for e in extra if e["kind"] == "text"]:
    w = f'width:{t["width"]}px;' if t.get("width") else "white-space:nowrap;"
    fw = "bold" if t.get("bold") else "normal"
    fs = "italic" if t.get("italic") else "normal"
    lh = t.get("lh", 1.4)
    body = html.escape(t["text"]).replace("\n", "<br>")
    out.append(f'<div style="position:absolute;left:{t["left"]}px;top:{t["top"]}px;{w}font-size:{t["size"]}px;font-weight:{fw};font-style:{fs};color:{t["color"]};line-height:{lh}">{body}</div>')
out.append("</div></body></html>")
open(f"{d}/{key}_preview.html", "w", encoding="utf-8").write("\n".join(out))
