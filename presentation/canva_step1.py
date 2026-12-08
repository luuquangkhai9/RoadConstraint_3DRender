"""Sinh thao tác bước 1: add_text cho mọi nhãn của trang (+ thao tác phụ từ extra.json đặt trước).
Cách dùng: python canva_step1.py <dir> <page> <page_id> [extra.json]  -> <page>_step1.json"""
import json, sys
d, key, pid = sys.argv[1:4]
ops = json.load(open(sys.argv[4], encoding="utf-8")) if len(sys.argv) > 4 else []
for t in json.load(open(f"{d}/{key}_texts.json", encoding="utf-8")):
    o = {"type": "add_text", "page_id": pid, "text": t["text"], "top": t["top"], "left": t["left"]}
    if t.get("width"):
        o["width"] = t["width"]
    ops.append(o)
json.dump(ops, open(f"{d}/{key}_step1.json", "w", encoding="utf-8"), ensure_ascii=False)
print(len(ops), "ops")
