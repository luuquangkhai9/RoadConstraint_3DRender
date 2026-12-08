"""Sinh thao tác bước 2 cho một trang: định dạng nhãn (theo id), chèn shape, đưa nhãn lên trên.
Cách dùng: python canva_step2.py <dir> <page> <ids.json>   (ids.json: {text: locator_id})
Ra: <page>_step2.json, <page>_step3.json
"""
import json, sys
d, key, idf = sys.argv[1:4]
texts = json.load(open(f"{d}/{key}_texts.json", encoding="utf-8"))
shapes = json.load(open(f"{d}/{key}_shapes.json", encoding="utf-8"))
ids = json.load(open(idf, encoding="utf-8"))
if isinstance(ids, dict) and "page" in ids:  # {"page": pid, "order": [element ids theo thứ tự texts]}
    ids = {t["text"]: ids["page"] + "-" + e for t, e in zip(texts, ids["order"])}
fmt, front = [], []
for t in texts:
    i = ids[t["text"]]
    f = {"font_size": t["size"], "color": t["color"], "font_weight": "bold" if t["bold"] else "normal",
         "line_height": 1.3}
    if t["italic"]:
        f["font_style"] = "italic"
    if t.get("align", "start") != "start":
        f["text_align"] = t["align"]
    fmt.append({"type": "format_text", "locator_id": i, "formatting": f})
    front.append({"type": "layer_element", "locator_id": i, "position": "front"})
json.dump(fmt + shapes + front, open(f"{d}/{key}_step2.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(front, open(f"{d}/{key}_step3.json", "w", encoding="utf-8"), ensure_ascii=False)
print(len(fmt), "format +", len(shapes), "shapes;", len(front), "layer")
