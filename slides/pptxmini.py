"""Ghi file PPTX tối thiểu bằng thư viện chuẩn (không cần python-pptx): hộp chữ, hình khối, ảnh, ghi chú người nói.

Dùng để dựng slide rồi nhập vào Canva. Trang 1280 x 720 px. Trong chữ: **đậm** để in đậm, xuống dòng = đoạn mới.
"""
import struct
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

PX = 9525                        # 1 px (96 dpi) = 9525 EMU
W, H = 1280, 720
NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
GRP = '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'


def emu(v):
    return int(round(v * PX))


def img_size(path):
    b = Path(path).read_bytes()
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", b[16:24])
    i = 2
    while i < len(b):
        if b[i] == 0xFF and b[i + 1] in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", b[i + 5:i + 9])
            return w, h
        i += 2 + struct.unpack(">H", b[i + 2:i + 4])[0]
    raise ValueError(path)


class Slide:
    def __init__(self, deck, bg):
        self.deck, self.bg, self.sh, self.rels, self.notes = deck, bg, [], [], ""

    def _id(self):
        return len(self.sh) + 2

    def _runs(self, text, size, color, bold, font):
        out = []
        for k, seg in enumerate(text.split("**")):
            if seg:
                b = int(bold or k % 2 == 1)
                out.append(f'<a:r><a:rPr lang="vi-VN" sz="{int(size * 75)}" b="{b}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
                           f'<a:latin typeface="{font}"/><a:ea typeface="{font}"/><a:cs typeface="{font}"/></a:rPr><a:t>{escape(seg)}</a:t></a:r>')
        return "".join(out)

    def text(self, x, y, w, h, text, size=22, color=None, bold=False, align="l", anchor="t", bullet=False, font=None, lh=1.1, gap=4):
        i, font, color = self._id(), font or self.deck.font, color or self.deck.ink
        ps = []
        for ln in text.split("\n"):
            bu = '<a:buFont typeface="Arial"/><a:buChar char="&#8226;"/>' if bullet else "<a:buNone/>"
            ind = ' marL="228600" indent="-228600"' if bullet else ""
            ps.append(f'<a:p><a:pPr algn="{align}"{ind}><a:lnSpc><a:spcPct val="{int(lh * 100000)}"/></a:lnSpc>'
                      f'<a:spcAft><a:spcPts val="{int(gap * 75)}"/></a:spcAft>{bu}</a:pPr>{self._runs(ln, size, color, bold, font)}</a:p>')
        self.sh.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Text {i}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="{anchor}"><a:noAutofit/></a:bodyPr>'
            f'<a:lstStyle/>{"".join(ps)}</p:txBody></p:sp>')

    def box(self, x, y, w, h, fill, line=None, radius=0.0, shape=None, lw=1.5):
        i = self._id()
        prst = shape or ("roundRect" if radius else "rect")
        av = (f'<a:avLst><a:gd name="adj" fmla="val {int(50000 * min(1, 2 * radius / min(w, h)))}"/></a:avLst>'
              if prst == "roundRect" else "<a:avLst/>")
        ln = f'<a:ln w="{emu(lw)}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>' if line else "<a:ln><a:noFill/></a:ln>"
        fl = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        self.sh.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Shape {i}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="{prst}">{av}</a:prstGeom>{fl}{ln}</p:spPr>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="vi-VN"/></a:p></p:txBody></p:sp>')

    def image(self, path, x, y, w=None, h=None, alt=""):
        iw, ih = img_size(path)
        if w is None:
            w = h * iw / ih
        if h is None:
            h = w * ih / iw
        rid, i = self.deck._media(self, path), self._id()
        self.sh.append(
            f'<p:pic><p:nvPicPr><p:cNvPr id="{i}" name="Image {i}" descr="{escape(alt)}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')
        return w, h

    def xml(self):
        return (HEAD + f'<p:sld {NS}><p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="{self.bg}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
                f'<p:spTree>{GRP}{"".join(self.sh)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>')


def rels(items):
    return (HEAD + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(f'<Relationship Id="{i}" Type="{t}" Target="{g}"/>' for i, t, g in items) + "</Relationships>")


class Deck:
    def __init__(self, font="Be Vietnam Pro", ink="12343B"):
        self.font, self.ink, self.slides, self.media = font, ink, [], {}

    def slide(self, bg="FFFFFF"):
        s = Slide(self, bg)
        self.slides.append(s)
        return s

    def _media(self, slide, path):
        path = str(Path(path).resolve())
        if path not in self.media:
            self.media[path] = f"image{len(self.media) + 1}{Path(path).suffix.lower()}"
        slide.rels.append(self.media[path])
        return f"rId{len(slide.rels) + 10}"

    def _theme(self):
        cols = dict(dk1=self.ink, lt1="FFFFFF", dk2="1F6F8B", lt2="F4FAFC", accent1="1F6F8B", accent2="A8D8EA", accent3="CBE9F3",
                    accent4="F4A58A", accent5="6FB7CF", accent6="3C8DA6", hlink="1F6F8B", folHlink="1F6F8B")
        fill = '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
        return (HEAD + '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Bien"><a:themeElements><a:clrScheme name="Bien">'
                + "".join(f'<a:{k}><a:srgbClr val="{v}"/></a:{k}>' for k, v in cols.items()) + '</a:clrScheme><a:fontScheme name="F">'
                + "".join(f'<a:{m}><a:latin typeface="{self.font}"/><a:ea typeface=""/><a:cs typeface=""/></a:{m}>' for m in ("majorFont", "minorFont"))
                + f'</a:fontScheme><a:fmtScheme name="F"><a:fillStyleLst>{fill * 3}</a:fillStyleLst><a:lnStyleLst>'
                + f'<a:ln w="6350">{fill}</a:ln>' * 3 + '</a:lnStyleLst><a:effectStyleLst>'
                + '<a:effectStyle><a:effectLst/></a:effectStyle>' * 3
                + f'</a:effectStyleLst><a:bgFillStyleLst>{fill * 3}</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>')

    def save(self, out):
        n = len(self.slides)
        tree = f'<p:cSld><p:spTree>{GRP}</p:spTree></p:cSld>'
        cmap = ('<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" '
                'accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>')
        ovr = '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'
        ct = [("/ppt/presentation.xml", "presentationml.presentation.main"), ("/ppt/slideMasters/slideMaster1.xml", "presentationml.slideMaster"),
              ("/ppt/slideLayouts/slideLayout1.xml", "presentationml.slideLayout"), ("/ppt/theme/theme1.xml", "theme"),
              ("/ppt/theme/theme2.xml", "theme"), ("/ppt/notesMasters/notesMaster1.xml", "presentationml.notesMaster")]
        ct += [(f"/ppt/slides/slide{i}.xml", "presentationml.slide") for i in range(1, n + 1)]
        ct += [(f"/ppt/notesSlides/notesSlide{i}.xml", "presentationml.notesSlide") for i in range(1, n + 1)]
        base = "application/vnd.openxmlformats-officedocument."
        types = (HEAD + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                 '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                 '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
                 '<Default Extension="jpg" ContentType="image/jpeg"/>'
                 + "".join(f'<Override PartName="{p}" ContentType="{base}{t}+xml"/>' for p, t in ct) + "</Types>")
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            w = z.writestr
            w("[Content_Types].xml", types)
            w("_rels/.rels", rels([("rId1", REL + "/officeDocument", "ppt/presentation.xml")]))
            w("ppt/presentation.xml", HEAD + f'<p:presentation {NS}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
              '<p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst><p:sldIdLst>'
              + "".join(f'<p:sldId id="{256 + i}" r:id="rId{i + 10}"/>' for i in range(1, n + 1))
              + f'</p:sldIdLst><p:sldSz cx="{emu(W)}" cy="{emu(H)}"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>')
            w("ppt/_rels/presentation.xml.rels", rels(
                [("rId1", REL + "/slideMaster", "slideMasters/slideMaster1.xml"), ("rId2", REL + "/notesMaster", "notesMasters/notesMaster1.xml"),
                 ("rId3", REL + "/theme", "theme/theme1.xml")] + [(f"rId{i + 10}", REL + "/slide", f"slides/slide{i}.xml") for i in range(1, n + 1)]))
            w("ppt/theme/theme1.xml", self._theme())
            w("ppt/theme/theme2.xml", self._theme())
            w("ppt/slideMasters/slideMaster1.xml", HEAD + f'<p:sldMaster {NS}>{tree}{cmap}<p:sldLayoutIdLst>'
              '<p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>')
            w("ppt/slideMasters/_rels/slideMaster1.xml.rels", rels([("rId1", REL + "/slideLayout", "../slideLayouts/slideLayout1.xml"),
                                                                    ("rId2", REL + "/theme", "../theme/theme1.xml")]))
            w("ppt/slideLayouts/slideLayout1.xml", HEAD + f'<p:sldLayout {NS} type="blank">{tree}{ovr}</p:sldLayout>')
            w("ppt/slideLayouts/_rels/slideLayout1.xml.rels", rels([("rId1", REL + "/slideMaster", "../slideMasters/slideMaster1.xml")]))
            w("ppt/notesMasters/notesMaster1.xml", HEAD + f'<p:notesMaster {NS}>{tree}{cmap}</p:notesMaster>')
            w("ppt/notesMasters/_rels/notesMaster1.xml.rels", rels([("rId1", REL + "/theme", "../theme/theme2.xml")]))
            for i, s in enumerate(self.slides, 1):
                w(f"ppt/slides/slide{i}.xml", s.xml())
                w(f"ppt/slides/_rels/slide{i}.xml.rels", rels(
                    [("rId1", REL + "/slideLayout", "../slideLayouts/slideLayout1.xml"), ("rId2", REL + "/notesSlide", f"../notesSlides/notesSlide{i}.xml")]
                    + [(f"rId{k + 11}", REL + "/image", f"../media/{m}") for k, m in enumerate(s.rels)]))
                paras = "".join(f'<a:p><a:r><a:rPr lang="vi-VN"/><a:t>{escape(t)}</a:t></a:r></a:p>' for t in (s.notes or " ").split("\n"))
                w(f"ppt/notesSlides/notesSlide{i}.xml", HEAD + f'<p:notes {NS}><p:cSld><p:spTree>{GRP}<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes"/>'
                  '<p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/>'
                  f'<p:txBody><a:bodyPr/><a:lstStyle/>{paras}</p:txBody></p:sp></p:spTree></p:cSld>{ovr}</p:notes>')
                w(f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels", rels([("rId1", REL + "/notesMaster", "../notesMasters/notesMaster1.xml"),
                                                                         ("rId2", REL + "/slide", f"../slides/slide{i}.xml")]))
            for p, m in self.media.items():
                z.write(p, f"ppt/media/{m}")
