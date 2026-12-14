"""Proje raporunu üniversite şablonu (geçen yılın raporu) üzerinden üretir.

Kullanım:  python docs/build_report.py
Girdi : 6_PROJE RAPORU_251225.docx (kapak, stiller ve altbilgiler buradan alınır)
Çıktı : Proje_Raporu_2026_TASLAK.docx

Metin içinde:
  **kalın**, __italik__, {{yer tutucu}} (sarı vurgulu: deney sonucu bekleyen yerler)
"""
from __future__ import annotations

import copy
import re
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "6_PROJE RAPORU_251225.docx"
OUT = ROOT / "Proje_Raporu_2026_TASLAK.docx"
FIG = Path(__file__).parent / "figures"
BULLET_NUM_ID = 900

doc = docx.Document(TEMPLATE)
body = doc.element.body
counters = {"Çizelge": 0, "Şekil": 0}


def etree_localname(el):
    return el.tag.split("}")[-1] if isinstance(el.tag, str) else ""


# ---------------------------------------------------------------- yardımcılar
def _no_numbering(p):
    """Şablondaki başlık stilleri iki ayrı listeye bağlı; numaraları elle yazıyoruz."""
    ppr = p._p.get_or_add_pPr()
    num = OxmlElement("w:numPr")
    for tag, val in (("w:ilvl", "0"), ("w:numId", "0")):
        el = OxmlElement(tag)
        el.set(qn("w:val"), val)
        num.append(el)
    ppr.insert(0, num) if ppr.find(qn("w:pStyle")) is None else ppr.find(qn("w:pStyle")).addnext(num)


def add_runs(p, text, size=None):
    for part in re.split(r"(\*\*.+?\*\*|__.+?__|\{\{.+?\}\})", text):
        if not part:
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("__"):
            r = p.add_run(part[2:-2]); r.italic = True
        elif part.startswith("{{"):
            r = p.add_run("[" + part[2:-2] + "]")
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        else:
            r = p.add_run(part)
        if size:
            r.font.size = Pt(size)
    return p


def H(level, text, page_break=False):
    p = doc.add_paragraph(style=f"Heading {level}")
    _no_numbering(p)
    add_runs(p, text)
    f = p.paragraph_format
    f.page_break_before = page_break
    f.space_before = Pt({1: 0, 2: 12, 3: 8}[level])
    f.space_after = Pt({1: 12, 2: 6, 3: 4}[level])
    f.keep_with_next = True
    return p


def P(text, align=None, size=None, after=6):
    p = doc.add_paragraph()
    add_runs(p, text, size)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    if align:
        p.alignment = align
    return p


def EQ(text):
    """Denklem satırı: ortalı, italik."""
    p = doc.add_paragraph()
    r = p.add_run(text); r.italic = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    return p


def _ensure_bullets():
    numbering = doc.part.numbering_part.element
    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(BULLET_NUM_ID))
    lvl = OxmlElement("w:lvl"); lvl.set(qn("w:ilvl"), "0")
    for tag, val in (("w:start", "1"), ("w:numFmt", "bullet"), ("w:lvlText", "•"), ("w:lvlJc", "left")):
        el = OxmlElement(tag); el.set(qn("w:val"), val); lvl.append(el)
    ppr = OxmlElement("w:pPr"); ind = OxmlElement("w:ind")
    ind.set(qn("w:left"), "567"); ind.set(qn("w:hanging"), "283"); ppr.append(ind); lvl.append(ppr)
    abstract.append(lvl)
    first_num = numbering.find(qn("w:num"))
    (first_num.addprevious(abstract) if first_num is not None else numbering.append(abstract))
    num = OxmlElement("w:num"); num.set(qn("w:numId"), str(BULLET_NUM_ID))
    an = OxmlElement("w:abstractNumId"); an.set(qn("w:val"), str(BULLET_NUM_ID)); num.append(an)
    numbering.append(num)


def B(text):
    """Madde işaretli paragraf."""
    p = doc.add_paragraph(style="List Paragraph")
    ppr = p._p.get_or_add_pPr()
    numpr = OxmlElement("w:numPr")
    for tag, val in (("w:ilvl", "0"), ("w:numId", str(BULLET_NUM_ID))):
        el = OxmlElement(tag); el.set(qn("w:val"), val); numpr.append(el)
    ppr.append(numpr)
    add_runs(p, text)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    return p


def caption(kind, text):
    counters[kind] += 1
    p = doc.add_paragraph()
    r = p.add_run(f"{kind} {counters[kind]}. "); r.bold = True; r.font.size = Pt(11)
    add_runs(p, text, 11)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6 if kind == "Şekil" else 10)
    p.paragraph_format.space_after = Pt(10 if kind == "Şekil" else 4)
    p.paragraph_format.keep_with_next = kind == "Çizelge"
    return counters[kind]


def _shade(cell, color):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), color)
    tcpr.append(shd)


def T(title, headers, rows, widths_cm, size=10):
    """Çizelge: başlık üstte, ilk satır kalın ve gri, satırlar sayfa arasında bölünmez."""
    caption("Çizelge", title)
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate([headers, *rows]):
        tr = t.rows[ri]
        trpr = tr._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit"); trpr.append(cant)
        if ri == 0:
            hdr = OxmlElement("w:tblHeader"); trpr.append(hdr)
        for ci, val in enumerate(row):
            cell = tr.cells[ci]
            cell.width = Cm(widths_cm[ci])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            add_runs(p, str(val), size)
            if ri == 0:
                for r in p.runs:
                    r.bold = True
                _shade(cell, "D9D9D9")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def F(path, title, width_cm=16):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption("Şekil", title)


def F_placeholder(note, title):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(18)
    add_runs(p, "{{ŞEKİL EKLENECEK: " + note + "}}")
    caption("Şekil", title)


# ---------------------------------------------------------------- kapak ve içindekiler
def set_text(p, text, bold=False):
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    add_runs(p, text, 14)
    for r in p.runs:
        r.bold = bold
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


children = list(body.iterchildren())
paras = {i: docx.text.paragraph.Paragraph(el, doc) for i, el in enumerate(children) if el.tag == qn("w:p")}
set_text(paras[12], "Türk Plaka Tanıma: Tespit Modellerinin Karşılaştırılması ve "
                    "Görüntü İşleme ile OCR İyileştirme")
set_text(paras[14], "Yıldıray Dönmez 1211602088")
set_text(paras[15], "Mustafa Erce Kayapınar 1201602055")
set_text(paras[16], "Galip Alperen {{Soyadı}} {{Öğrenci No}}")
set_text(paras[19], "{{Danışman 1 — geçen yıl: Doç. Dr. Emir Öztürk}}", bold=True)
set_text(paras[20], "{{Danışman 2 — geçen yıl: Arş. Gör. Oğuz Kırat}}", bold=True)
set_text(paras[23], "Edirne - 2026", bold=True)

# Eski içindekiler (elle yazılmış sayfa numaraları) yerine Word'ün güncelleyeceği TOC alanı
toc_p = OxmlElement("w:p")
for kind, payload in (("begin", None), ("instr", ' TOC \\o "1-3" \\h \\z \\u '), ("separate", None),
                      ("text", "İçindekileri güncellemek için buraya sağ tıklayıp “Alanı Güncelleştir” seçin."),
                      ("end", None)):
    r = OxmlElement("w:r")
    if kind == "instr":
        t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve"); t.text = payload; r.append(t)
    elif kind == "text":
        t = OxmlElement("w:t"); t.text = payload; r.append(t)
    else:
        fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r.append(fc)
    toc_p.append(r)
children[25].addprevious(toc_p)
body.remove(children[25])

# Word açılışta alanları (içindekiler) güncellesin
upd = OxmlElement("w:updateFields"); upd.set(qn("w:val"), "true")
_settings = doc.settings.element
_after = {"hdrShapeDefaults", "footnotePr", "endnotePr", "compat", "docVars", "rsids", "mathPr",
          "attachedSchema", "themeFontLang", "clrSchemeMapping", "doNotIncludeSubdocsInStats",
          "doNotAutoCompressPictures", "forceUpgrade", "captions", "readModeInkLockDown",
          "smartTagType", "schemaLibrary", "shapeDefaults", "doNotEmbedSmartTags",
          "decimalSymbol", "listSeparator"}
_anchor = next((c for c in _settings if etree_localname(c) in _after), None)
(_anchor.addprevious(upd) if _anchor is not None else _settings.append(upd))

# Eski gövde metnini sil (bölüm sonu paragrafı [26] ve son sectPr kalır)
for el in children[27:]:
    if el.tag != qn("w:sectPr"):
        body.remove(el)

_ensure_bullets()

# ================================================================ 1. GİRİŞ
H(1, "1. GİRİŞ VE PROJENİN TANITIMI")
H(2, "1.1. Problem Tanımı ve Amaç")
P("Otomatik plaka tanıma (__Automatic License Plate Recognition__, ALPR); otopark, otoyol geçişi, "
  "site girişi ve trafik denetimi gibi uygulamalarda araçları insan müdahalesi olmadan tanımlamak "
  "için kullanılır [18]. Problem iki aşamalıdır: görüntüde plakanın yerinin bulunması (tespit) ve "
  "plakadaki karakterlerin okunması (optik karakter tanıma, OCR). Tespit aşaması günümüzde derin "
  "öğrenme tabanlı nesne dedektörleriyle yüksek başarıyla yapılabilmektedir. Okuma aşamasının "
  "başarısı ise plaka kesitinin kalitesine (çözünürlük, aydınlatma, eğiklik, gürültü) sıkı biçimde "
  "bağlıdır. Bu nedenle klasik sayısal görüntü işleme teknikleri, OCR öncesinde kesitin "
  "iyileştirilmesinde hâlâ belirleyici bir rol oynar [17].")
P("Bu projenin amaçları şunlardır:")
B("İki farklı mimari ailesinden birer dedektörü, CNN tabanlı **YOLO11n** [2] ve Transformer tabanlı "
  "**RT-DETR-L** [3], aynı veri, aynı giriş boyutu ve bağımsız bir test kümesi üzerinde doğruluk, hız "
  "ve model boyutu açısından karşılaştırmak.")
B("OCR öncesi uygulanan her klasik görüntü işleme adımının (CLAHE, bilateral filtre, Otsu ve adaptif "
  "eşikleme, keskinleştirme, Hough dönüşümü ile eğiklik düzeltme, perspektif düzeltme) plaka okuma "
  "doğruluğuna katkısını bir **ablation deneyiyle** ölçmek ve iki OCR motorunu (EasyOCR [8], "
  "PaddleOCR [9]) karşılaştırmak.")
B("Gürültü, bulanıklık, düşük ışık, sıkıştırma ve döndürme gibi bozulmalar altında hem tespitin hem "
  "okumanın ne kadar **dayanıklı** olduğunu ölçmek [16].")
B("Bu bileşenleri; video üzerinde araç takibi ve okuma oylaması yapan, sonuçları kaydeden ve web "
  "arayüzünden kullanılabilen gerçek zamanlı bir sisteme dönüştürmek.")

H(2, "1.2. Önceki Sürüm ve Bu Sürümdeki Değişiklikler")
P("Bu çalışma, aynı dersin 2025 yılındaki dönem projesinin geliştirilmiş sürümüdür. İlk sürümde "
  "YOLO11n ve RT-DETR modelleri eğitilmiş ve EasyOCR ile canlı kamera uygulaması yapılmıştı. "
  "Sürümün yeniden incelenmesinde şu yöntemsel eksikler belirlenmiştir:")
B("Veri seti sabit bir tohum (seed) kullanılmadan %80/%20 bölünmüş, ayrı bir test kümesi "
  "ayrılmamıştı. Raporlanan değerler, en iyi ağırlığın seçiminde de kullanılan doğrulama kümesinde "
  "ölçülmüştü; bu durum sonuçları iyimser gösterir.")
B("İki model farklı giriş boyutlarında (640 ve 480 piksel) eğitilip ölçülmüştü; bu da hız "
  "karşılaştırmasını eşitsiz kılıyordu.")
B("OCR doğruluğu hiç ölçülmemiş, ön işleme adımlarının etkisi test edilmemişti.")
B("Bazı sonuç cümleleri ölçülen değerlerle çelişiyordu: ölçümlerde YOLO11n tüm metriklerde önde "
  "olmasına rağmen RT-DETR'ın daha yüksek doğruluk sağladığı ifade edilmişti.")
P("Bu sürümde yapılan değişiklikler Çizelge 1'de özetlenmiştir.")
T("Önceki sürüm ile bu sürümün karşılaştırması.",
  ["Konu", "Önceki sürüm (2025)", "Bu sürüm (2026)"],
  [["Veri bölme", "%80 / %20, tohumsuz, test kümesi yok",
    "%70 / %15 / %15, sabit tohum (42), kopya görüntüler aynı kümede, otomatik sızıntı kontrolü"],
   ["Karşılaştırma", "Doğrulama kümesinde; giriş boyutu 640 ve 480",
    "Test kümesinde; iki model de 640, batch = 1; GPU, CPU ve OCR dahil hız"],
   ["OCR ön işleme", "Sabit adımlar, etkisi ölçülmedi", "10 hatlı ablation deneyi"],
   ["OCR doğruluğu", "Ölçülmedi", "Etiketli test plakalarında plaka doğruluğu ve CER"],
   ["OCR motoru", "EasyOCR ve PaddleOCR ayrı betiklerde denendi", "İkisi aynı deneyde karşılaştırıldı"],
   ["Plaka formatı", "Yok", "İl kodu + harf + rakam kuralıyla konumsal karakter düzeltme"],
   ["Dayanıklılık", "Yok", "6 bozulma × 3 şiddet (tespit ve OCR)"],
   ["Uygulama", "Tek kare OCR, tüm plakalar için tek metin",
    "ByteTrack takip, kimlik başına oylama, CSV kaydı, video, web arayüzü, iki model yan yana"]],
  [3.0, 5.4, 7.6])

H(2, "1.3. Raporun Düzeni")
P("Bölüm 2'de gereksinimler ve veri seti, Bölüm 3'te sistemin tasarımı ve kullanılan görüntü işleme "
  "yöntemleri, Bölüm 4'te geliştirme süreci, Bölüm 5'te deneyler ve sonuçları, Bölüm 6'da ise genel "
  "değerlendirme yer almaktadır.")

# ================================================================ 2. GEREKSİNİM
H(1, "2. GEREKSİNİM ANALİZİ", page_break=True)
H(2, "2.1. İşlevsel ve İşlevsel Olmayan Gereksinimler")
P("Sistemden beklenen işlevler şunlardır:")
B("**G1.** Görüntü, video dosyası ve kamera akışında Türk plakalarını tespit etmek.")
B("**G2.** Plakadaki metni okuyup Türk plaka formatına göre doğrulamak ve düzeltmek.")
B("**G3.** Videoda aynı aracın plakasını kareler boyunca takip ederek tek ve kararlı bir sonuç üretmek.")
B("**G4.** Kesinleşen plakaları zaman bilgisiyle CSV dosyasına kaydetmek.")
B("**G5.** Model, OCR motoru ve ön işleme hattı seçilebilen, iki modeli yan yana karşılaştırabilen "
  "bir kullanıcı arayüzü sunmak.")
P("İşlevsel olmayan gereksinimler ise şunlardır: deneylerin tekrarlanabilir olması (sabit tohum, "
  "tek komutla çalışan betikler), raporlanan her sayının bir betik çıktısına dayanması ve sistemin "
  "tüketici sınıfı bir dizüstü GPU'sunda video akışını gerçek zamanlıya yakın işleyebilmesi.")

H(2, "2.2. Donanım")
T("Geliştirme ve deneylerde kullanılan donanım.",
  ["Bileşen", "Özellik"],
  [["Ekran kartı (GPU)", "NVIDIA GeForce RTX 5050 Laptop GPU, 8 GB bellek"],
   ["İşlemci (CPU)", "AMD Ryzen 7 260 (Radeon 780M tümleşik grafik)"],
   ["Bellek (RAM)", "16 GB"],
   ["İşletim sistemi", "Windows 11 Home"],
   ["Kamera", "{{Kullanılan web kamerası ve çözünürlüğü}}"]],
  [4.0, 12.0])

H(2, "2.3. Yazılım ve Kütüphaneler")
T("Kullanılan yazılımlar ve sürümleri.",
  ["Yazılım", "Sürüm", "Kullanım amacı"],
  [["Python", "3.12.10", "Tüm betikler"],
   ["PyTorch (CUDA 12.8)", "2.11.0", "Derin öğrenme altyapısı, GPU hesaplama"],
   ["Ultralytics", "8.4.236", "YOLO11n ve RT-DETR-L eğitimi, değerlendirme, ByteTrack"],
   ["OpenCV", "4.10", "Görüntü işleme adımları, video okuma/yazma"],
   ["EasyOCR", "1.7.2", "OCR motoru (CRAFT + CRNN)"],
   ["PaddlePaddle / PaddleOCR", "3.3.1 / 3.8.0", "OCR motoru (PP-OCR)"],
   ["Gradio", "6.33.0", "Web arayüzü"],
   ["NumPy, pandas, Matplotlib", "2.3.5 / – / –", "Hesaplama, tablo ve grafikler"],
   ["pytest", "9.2.0", "Birim testleri"]],
  [4.6, 3.0, 8.4])

H(2, "2.4. Veri Seti")
P("Çalışmada Kaggle üzerinde yayımlanan __Turkish License Plate Dataset__ [1] kullanılmıştır. Veri "
  "seti 1955 adet JPG görüntü ve her görüntü için YOLO biçiminde bir etiket dosyası içerir. Etiket "
  "dosyasının her satırı tek bir plakayı “sınıf x_merkez y_merkez genişlik yükseklik” biçiminde, "
  "görüntü boyutuna göre normalize edilmiş olarak verir; tek sınıf (plate) vardır. Görüntülerin "
  "büyük bölümü araç ilanı fotoğraflarıdır: araçlar çoğunlukla önden veya arkadan, gün ışığında ve "
  "farklı açılarla çekilmiştir; görüntülerde ilan sitesinin filigranı bulunmaktadır. Görüntülerin "
  "1877'sinde tek, 78'inde iki ile beş arası plaka vardır; toplam 2070 plaka kutusu etiketlidir.")
P("Etiketler incelendiğinde 7 görüntüde genişliği veya yüksekliği sıfıra yakın (görüntünün "
  "%0,3'ünden küçük) 8 kutu bulunmuştur. Bunlar etiketleme sırasında yapılmış yanlış tıklamalardır; "
  "hiçbir model bu “plakaları” bulamayacağı için ölçümleri haksız biçimde düşürürler. Bu kutular "
  "bölme sırasında atılmış, geriye 2062 kutu kalmıştır.")
P("Veri setinde yalnızca plakanın **konumu** etiketlidir, plakada **ne yazdığı** yoktur. OCR "
  "doğruluğunu ölçebilmek için test kümesindeki plakaların metinleri proje ekibi tarafından ayrıca "
  "etiketlenmiştir (Bölüm 4.4). Bölme sonrası küme büyüklükleri Çizelge 4'te verilmiştir.")
T("Veri setinin eğitim, doğrulama ve test kümelerine bölünmesi.",
  ["Küme", "Oran", "Görüntü", "Plaka kutusu"],
  [["Eğitim", "%70,0", "1368", "1434"], ["Doğrulama", "%15,0", "293", "325"],
   ["Test", "%15,0", "294", "303"], ["Toplam", "%100", "1955", "2062"]],
  [4.0, 3.0, 4.0, 4.0])

# ================================================================ 3. TASARIM
H(1, "3. TASARIM", page_break=True)
H(2, "3.1. Sistem Mimarisi")
P("Sistem, Şekil 1'de gösterilen sekiz aşamalı bir hattan oluşur. Girdi karesinde plaka önce derin "
  "öğrenme dedektörüyle bulunur. Videoda her plaka ByteTrack ile takip edilerek bir kimlik (ID) "
  "alır. Plaka kesiti %10 kenar payıyla kesilir, klasik görüntü işleme adımlarıyla iyileştirilir ve "
  "OCR motoruna verilir. OCR çıktısı Türk plaka formatına göre doğrulanıp düzeltilir. Aynı kimliğe "
  "ait geçerli okumalar oylanır ve en az iki kez aynı okunan metin “kesinleşmiş plaka” olarak ekrana "
  "ve CSV kaydına yazılır.")
F(FIG / "sekil_is_akisi.png", "Plaka tanıma sisteminin iş akışı.", 16)

H(2, "3.2. Tespit Modelleri")
H(3, "3.2.1. YOLO11n (CNN tabanlı, tek aşamalı)")
P("YOLO11 [2], Ultralytics'in tek aşamalı (__one-stage__) nesne dedektörü ailesidir; “n” (nano) en "
  "küçük ölçeğidir. Mimari üç bölümden oluşur:")
B("**Omurga (backbone):** Evrişim katmanları ve **C3k2** blokları ile öznitelik çıkarır. C3k2, CSP "
  "(__Cross Stage Partial__) darboğaz yapısının bir türevidir: öznitelik haritasının bir kısmını "
  "evrişim bloklarından geçirip diğer kısmıyla birleştirerek parametre sayısını düşük tutar. "
  "Omurganın sonunda farklı boyutlu havuzlamaları birleştiren **SPPF** ve uzamsal dikkat uygulayan "
  "**C2PSA** blokları bulunur.")
B("**Boyun (neck):** Farklı ölçeklerdeki öznitelik haritalarını yukarı örnekleme ve birleştirme ile "
  "kaynaştırır (FPN/PAN yapısı); böylece küçük nesneler (uzaktaki plakalar) de temsil edilir.")
B("**Baş (head):** Çapasız (__anchor-free__) ve sınıflandırma/kutu kollarına ayrılmış bir yapıdır. "
  "Her konum için sınıf skoru ve kutu kenarlarına uzaklık tahmin edilir; kutu regresyonu Dağılım "
  "Odak Kaybı (DFL) ve CIoU kaybıyla öğrenilir.")
P("Model eğitimde her nesneye birden çok aday tahmin atadığından, çıkarımda aynı plaka için birden "
  "fazla kutu üretilebilir. Bu kutular **Maksimum Olmayanı Bastırma** (NMS) [25] ile elenir: en "
  "yüksek güven skorlu kutu seçilir ve onunla IoU değeri eşikten büyük olan diğer kutular silinir.")
H(3, "3.2.2. RT-DETR-L (Transformer tabanlı, uçtan uca)")
P("RT-DETR [3], DETR [4] ailesinin gerçek zamanlı çalışacak şekilde tasarlanmış üyesidir. Mimari "
  "şu bileşenlerden oluşur:")
B("**CNN omurga:** Görüntüden çok ölçekli öznitelik haritaları (S3, S4, S5) çıkarır.")
B("**Verimli hibrit kodlayıcı:** **AIFI** modülü öz-dikkat (__self-attention__) işlemini yalnızca en "
  "düşük çözünürlüklü S5 haritasına uygular; böylece görüntünün küresel bağlamı düşük maliyetle "
  "yakalanır. **CCFM** modülü ise ölçekler arası birleştirmeyi evrişim tabanlı bloklarla yapar.")
B("**IoU-duyarlı sorgu seçimi:** Kodlayıcı çıktısından en yüksek skorlu konumlar seçilerek "
  "Transformer kod çözücüsüne başlangıç nesne sorguları (__object queries__) olarak verilir.")
B("**Kod çözücü:** Sorgular, çapraz dikkat ile öznitelik haritalarından bilgi toplayıp her biri "
  "en fazla bir nesneye karşılık gelecek şekilde kutu ve sınıf tahmin eder.")
P("RT-DETR'ın NMS gerektirmemesinin nedeni eğitim biçimidir: tahminler ile gerçek kutular "
  "**Macar algoritması** [22] ile birebir eşleştirilir; her gerçek nesneye yalnızca bir tahmin "
  "atandığı için model aynı nesne için tek kutu üretmeyi öğrenir.")
H(3, "3.2.3. Mimarilerin Karşılaştırılması")
T("YOLO11n ve RT-DETR-L mimarilerinin karşılaştırılması (parametre ve GFLOPs proje kodu ile "
  "640×640 giriş için hesaplanmıştır).",
  ["Özellik", "YOLO11n", "RT-DETR-L"],
  [["Mimari ailesi", "CNN, tek aşamalı", "CNN omurga + Transformer kodlayıcı/kod çözücü"],
   ["Bağlam", "Yerel (evrişim çekirdeği)", "Küresel (öz-dikkat)"],
   ["Eğitimde eşleştirme", "Bir nesneye çok tahmin", "Birebir (Macar algoritması)"],
   ["Son işlem", "NMS gerekir", "NMS gerekmez"],
   ["Parametre sayısı", "2,59 milyon", "32,81 milyon"],
   ["Hesap yükü (GFLOPs)", "6,5", "109,9"]],
  [4.4, 5.0, 6.6])

H(2, "3.3. Plaka Kesitinin Ön İşlenmesi")
P("Dedektörün verdiği kutu, OCR'a verilmeden önce aşağıdaki klasik görüntü işleme adımlarından "
  "geçirilebilir. Adımlar birbirinden bağımsız fonksiyonlar olarak yazılmıştır ve sırayla "
  "uygulanır; böylece her adımın OCR'a katkısı ayrı ayrı ölçülebilir (Bölüm 5.4). Kullanılan "
  "parametreler Çizelge 6'da özetlenmiştir.")
H(3, "3.3.1. Kenar Payı ve Boyut Normalizasyonu")
P("Dedektör kutusu plakanın kenarına çok yakın olabildiğinden, kutu her yönde genişlik ve "
  "yüksekliğinin %10'u kadar büyütülerek kesilir; böylece kenardaki karakterlerin kesilmesi önlenir. "
  "Kesit daha sonra yüksekliği 128 piksel olacak şekilde ölçeklenir: büyütmede bikübik (__bicubic__), "
  "küçültmede alan (__area__) aradeğerlemesi kullanılır. Sabit yükseklik, karakter boyutunu OCR "
  "modelinin en iyi çalıştığı aralığa getirir.")
H(3, "3.3.2. Gri Tona Dönüştürme ve CLAHE")
P("Renkli kesit gri tona dönüştürülür. Ardından **Kontrast Sınırlı Uyarlanabilir Histogram "
  "Eşitleme** (CLAHE) [12] uygulanır. Görüntü 8×8 karoya bölünür ve her karonun histogramı ayrı "
  "eşitlenir; histogram değerleri bir kırpma sınırında (2,0) kesilip fazlası tüm seviyelere "
  "dağıtılarak gürültünün aşırı güçlenmesi önlenir. Karo sınırlarındaki süreksizlik bilineer "
  "aradeğerleme ile giderilir. CLAHE, gölgeli veya parlama olan plakalarda yerel kontrastı artırır.")
H(3, "3.3.3. Bilateral Filtre")
P("Bilateral filtre [11], gürültüyü azaltırken kenarları korur. Her piksel, komşularının hem "
  "uzamsal yakınlığa hem de parlaklık benzerliğine göre ağırlıklandırılmış ortalamasıyla değiştirilir:")
EQ("I′(p) = (1 / Wₚ) · Σ_q I(q) · G_σs(‖p − q‖) · G_σr(|I(p) − I(q)|)")
P("Burada G_σs uzamsal, G_σr parlaklık Gauss çekirdeğidir ve Wₚ ağırlıkların toplamıdır. Parlaklık "
  "farkı büyük olan (kenarın öbür tarafındaki) pikseller düşük ağırlık aldığı için karakter "
  "kenarları bulanıklaşmaz. Komşuluk çapı 9, σ_s = σ_r = 75 kullanılmıştır.")
H(3, "3.3.4. Otsu ve Adaptif Eşikleme")
P("**Otsu yöntemi** [10], gri seviye histogramını iki sınıfa ayıran ve sınıflar arası varyansı "
  "en büyük yapan eşiği seçer:")
EQ("t* = argmaxₜ  ω₀(t) · ω₁(t) · [μ₀(t) − μ₁(t)]²")
P("ω₀, ω₁ sınıfların olasılıkları, μ₀, μ₁ ortalamalarıdır. Otsu tek bir global eşik kullandığı için "
  "plakanın bir kısmı gölgedeyse başarısız olabilir. **Adaptif eşikleme** bu durumda her piksel için "
  "ayrı bir eşik hesaplar: T(x, y), pikselin 31×31 komşuluğunun Gauss ağırlıklı ortalamasından sabit "
  "C = 10 çıkarılarak bulunur. Her iki yöntemin çıktısında siyah pikseller çoğunluktaysa görüntü "
  "ters çevrilir; böylece OCR'a her zaman beyaz zemin üzerinde siyah yazı verilir.")
H(3, "3.3.5. Keskinleştirme")
P("Bulanık kesitlerde karakter kenarlarını belirginleştirmek için **keskinleştirme maskesi** "
  "(__unsharp masking__) uygulanır: I_s = 1,5 · I − 0,5 · (G_σ=3 ∗ I). Görüntüden bulanık kopyasının "
  "bir kısmı çıkarılarak yüksek frekanslı bileşenler (kenarlar) güçlendirilir.")
H(3, "3.3.6. Hough Dönüşümü ile Eğiklik Düzeltme")
P("Açılı çekilmiş fotoğraflarda plaka yatayla bir açı yapar ve OCR'ın başarısı düşer. Açıyı bulmak "
  "için önce **Canny kenar dedektörü** [13] (eşikler 50 ve 150) uygulanır. Kenar görüntüsünde "
  "**olasılıksal Hough dönüşümü** [14, 15] ile doğru parçaları aranır (ρ = 1 piksel, θ = 1°, oy "
  "eşiği 30, en kısa doğru = kesit genişliğinin üçte biri). Hough dönüşümü her kenar pikselini "
  "(ρ, θ) parametre uzayında olası tüm doğrulara oy olarak ekler; çok oy alan (ρ, θ) değerleri "
  "görüntüdeki doğrulara karşılık gelir. Yatayla 30°'den küçük açı yapan doğruların (plakanın üst "
  "ve alt kenarı, karakter satırı) açılarının **medyanı** plakanın eğikliği olarak alınır; medyan, "
  "tek tük yanlış doğrulara karşı dayanıklıdır. Açı 1°'den büyükse kesit, merkezi etrafında bu açı "
  "kadar afin dönüşümle döndürülür.")
H(3, "3.3.7. Perspektif Düzeltme")
P("Plaka yalnızca dönmüş değil, kameraya göre eğik bir düzlemde duruyorsa dikdörtgen yerine yamuk "
  "görünür. Bu durumda Canny kenarlarından en büyük dış kontur bulunur ve Douglas–Peucker "
  "yöntemiyle (çevrenin %2'si toleransla) çokgene yaklaştırılır. Sonuç dört köşeliyse ve kontur "
  "kesitin en az %30'unu kaplıyorsa, dört köşe ile hedef dikdörtgen arasındaki **homografi** "
  "(3×3 perspektif dönüşüm matrisi) hesaplanır ve plaka düz bir dikdörtgene dönüştürülür. Dörtgen "
  "bulunamazsa görüntü değiştirilmez.")
T("Ön işleme adımları ve parametreleri.",
  ["Adım", "Yöntem", "Parametreler"],
  [["Kenar payı", "Kutuyu büyütme", "Her yönde %10"],
   ["Boyut", "Bikübik / alan aradeğerleme", "Yükseklik 128 piksel"],
   ["Kontrast", "CLAHE", "Kırpma 2,0; 8×8 karo"],
   ["Gürültü", "Bilateral filtre", "d = 9; σ_s = σ_r = 75"],
   ["İkili görüntü", "Otsu", "Otomatik eşik"],
   ["İkili görüntü", "Adaptif (Gauss)", "Blok 31×31; C = 10"],
   ["Keskinlik", "Unsharp masking", "σ = 3; ağırlık 1,5 / −0,5"],
   ["Eğiklik", "Canny + olasılıksal Hough", "Canny 50/150; |açı| < 30°; döndürme ≥ 1°"],
   ["Perspektif", "Kontur + homografi", "ε = %2 çevre; alan ≥ %30"]],
  [3.0, 5.6, 7.4])
F_placeholder("results/ocr_ablation/adimlar_ornek.png",
              "Örnek plakalarda ön işleme adımlarının çıktıları.")

H(2, "3.4. OCR Motorları ve Okuma Sırası")
P("**EasyOCR** [8], metin bölgelerini CRAFT [6] ağıyla bulur ve her bölgeyi CRNN [7] tarzı bir "
  "tanıma ağıyla (evrişimli öznitelik çıkarıcı + çift yönlü LSTM + CTC kod çözme) okur. Plakalarda "
  "yalnızca büyük harf ve rakam bulunduğundan EasyOCR'a bu 36 karakterlik bir izin listesi "
  "(__allowlist__) verilmiştir; listesiz kullanım da ablation deneyinde ayrıca ölçülmüştür. "
  "**PaddleOCR** [9] ise PP-OCR ailesinin metin tespit ve tanıma modellerini kullanır.")
P("OCR motorları metni parçalar hâlinde döndürür. Kare (iki satırlı) plakalarda parçaların doğru "
  "sırada birleştirilmesi için parçalar önce dikey merkezlerine göre sıralanır; bir parçanın merkezi "
  "önceki satırın merkezinden parça yüksekliğinin yarısından fazla aşağıdaysa yeni satır başlatılır. "
  "Her satırdaki parçalar soldan sağa birleştirilir. Güven skoru 0,3'ün altındaki parçalar atılır.")

H(2, "3.5. Türk Plaka Formatı ve Konumsal Karakter Düzeltme")
P("Türk plakaları il kodu (01–81), 1–3 harf ve 2–4 rakamdan oluşur [21]. Harf ve rakam "
  "sayılarının izin verilen birleşimleri Çizelge 7'de verilmiştir.")
T("Türk plakasında izin verilen yerleşimler.",
  ["Harf sayısı", "Rakam sayısı", "Örnek"],
  [["1", "4", "34 A 1234"], ["2", "3 veya 4", "34 AB 123, 34 AB 1234"],
   ["3", "2 veya 3", "34 ABC 12, 34 ABC 123"]],
  [4.0, 4.0, 8.0])
P("OCR motorları birbirine benzeyen karakterleri sık karıştırır (O–0, I–1, B–8, S–5 gibi). Ancak "
  "plakada her konumun harf mi rakam mı olacağı bellidir. Bu bilgi kullanılarak şu algoritma "
  "uygulanır:")
B("Metin büyük harfe çevrilir, Türkçe karakterler Latin karşılıklarına dönüştürülür ve harf/rakam "
  "dışındaki her şey silinir. Başta “TR” (mavi AB bandı) varsa atılır.")
B("Her izinli yerleşim için metin il kodu, harf ve rakam bölümlerine ayrılır. Rakam olması gereken "
  "konumdaki harfler rakama (O→0, I→1, Z→2, S→5, B→8, G→6 ...), harf olması gereken konumdaki rakamlar "
  "harfe (0→O, 1→I, 8→B, 5→S ...) çevrilir; çevrilemeyen karakter varsa yerleşim reddedilir.")
B("İl kodu 01–81 aralığında değilse yerleşim reddedilir. Kenarlardaki en fazla ikişer fazla "
  "karakterin (çerçeve, vida) atıldığı adaylar da denenir.")
B("Her aday için maliyet = düzeltilen karakter sayısı + atılan karakter sayısı hesaplanır; maliyeti "
  "en düşük aday seçilir. Maliyet 2'den büyükse metin geçersiz sayılır.")
P("Maliyet sınırı, geliştirme sırasında yapılan bir testte gerekli olduğu görülerek eklenmiştir: "
  "sınır olmadığında “İSTANBUL” gibi alakasız bir yazı beş düzeltmeyle “15 TAN 801” plakasına "
  "dönüştürülebiliyordu. Algoritmanın davranışı birim testleriyle doğrulanmıştır; örneğin “O6 AB "
  "123” → “06 AB 123”, “34 A8C 123” → “34 ABC 123”, “TR34ABC123” → “34 ABC 123” olarak düzeltilir, "
  "“99 ABC 123” (geçersiz il kodu) ise reddedilir.")

H(2, "3.6. Video Akışında Takip ve Oylama")
P("Tek bir karede OCR hatası olması olasıdır. Videoda aynı plaka çok sayıda karede göründüğü için "
  "bu fazlalık hatayı azaltmak için kullanılır. Her plaka **ByteTrack** [5] ile takip edilir. "
  "ByteTrack, mevcut izlerin konumunu Kalman filtresiyle tahmin eder ve tespitleri izlere IoU "
  "benzerliğiyle iki aşamada eşleştirir: önce yüksek güvenli tespitler, ardından eşleşmeyen izler "
  "için düşük güvenli tespitler kullanılır. İkinci aşama, kısmen örtülen veya bulanıklaşan "
  "plakaların izinin kopmamasını sağlar.")
P("Her iz (kimlik) için OCR her karede değil, varsayılan olarak 5 karede bir çalıştırılır; bu "
  "işlem yükünü azaltır. Yalnızca plaka formatına uyan okumalar o kimlik altında oylanır. Aynı metin "
  "en az 2 kez okunduğunda plaka kesinleşir, kutu yeşile döner ve kayıt CSV dosyasına (zaman, kare, "
  "kimlik, plaka, oy sayısı) yazılır. Henüz kesinleşmemiş en olası okuma ekranda “?” ile gösterilir.")

H(2, "3.7. Kullanıcı Arayüzü")
P("Sistem iki biçimde kullanılabilir. Komut satırı uygulaması (main.py) kamera, video veya tek "
  "görüntü üzerinde çalışır. Web arayüzü (gui.py) Gradio [20] ile yazılmıştır ve üç sekmeden "
  "oluşur: **Görüntü** (dosya, web kamerası veya panodan tek görüntü), **Video** (takip, kesinleşen "
  "plakalar tablosu ve CSV) ve **Karşılaştırma**. Karşılaştırma sekmesinde aynı görüntü veya video "
  "YOLO11n ve RT-DETR-L ile aynı anda işlenir; sonuçlar yan yana, tespit ve OCR süreleriyle "
  "birlikte gösterilir. Tespit modeli, OCR motoru ve ön işleme hattı arayüzden seçilir.")
F_placeholder("Web arayüzünün Karşılaştırma sekmesinin ekran görüntüsü",
              "Web arayüzü: iki modelin aynı görüntü üzerinde karşılaştırılması.")

# ================================================================ 4. GELİŞTİRME
H(1, "4. GELİŞTİRME", page_break=True)
H(2, "4.1. Proje Yapısı")
P("Kod, ortak işlevleri içeren bir paket (plate/) ve her biri tek bir işi yapan betiklerden "
  "oluşur (Çizelge 8). Bu yapı sayesinde uygulama ve deneyler aynı ön işleme, OCR ve format kodunu "
  "kullanır; deneyde ölçülen hat ile uygulamada çalışan hat aynıdır.")
T("Proje dosyaları ve görevleri.",
  ["Dosya", "Görevi"],
  [["plate/preprocess.py", "Ön işleme adımları (Bölüm 3.3)"],
   ["plate/ocr.py", "EasyOCR ve PaddleOCR için ortak arayüz, satır sıralama"],
   ["plate/plate_format.py", "Plaka formatı doğrulama ve karakter düzeltme"],
   ["plate/pipeline.py", "Tespit + takip + OCR + oylama hattı"],
   ["plate/corruptions.py", "Dayanıklılık testi bozulmaları"],
   ["plate/dataset_utils.py", "Görüntü-etiket eşleştirme, md5 ve dHash ile kopya tespiti"],
   ["split_dataset.py, check_leakage.py", "Veri bölme ve sızıntı kontrolü"],
   ["train.py", "İki modelin eğitimi"],
   ["evaluate_detectors.py", "Test kümesinde doğruluk ve hız karşılaştırması"],
   ["label_plates.py", "Test plakalarının metnini etiketleme aracı"],
   ["ocr_ablation.py, robustness_test.py", "OCR ablation ve dayanıklılık deneyleri"],
   ["main.py, gui.py", "Komut satırı uygulaması ve web arayüzü"],
   ["tests/test_core.py", "Birim testleri"]],
  [5.6, 10.4])

H(2, "4.2. Veri Bölme ve Sızıntı Önleme")
P("İlan fotoğraflarından oluşan veri setlerinde aynı fotoğrafın birden fazla kez yer alması "
  "olasıdır. Böyle iki kopyadan biri eğitim, diğeri test kümesine düşerse model test görüntüsünü "
  "eğitimde “görmüş” olur ve sonuçlar gerçekte olduğundan iyi çıkar (veri sızıntısı). Bunu önlemek "
  "için bölmeden önce kopya görüntüler gruplanmıştır:")
B("**Birebir kopyalar** dosya içeriğinin MD5 özetiyle bulunur.")
B("**Görsel olarak çok benzer kopyalar** (yeniden boyutlandırılmış veya yeniden sıkıştırılmış) "
  "**dHash** [19] ile bulunur: görüntü gri tona çevrilip 9×8 piksele küçültülür, yan yana her piksel "
  "çifti karşılaştırılarak 64 bitlik bir parmak izi elde edilir. Parmak izleri arasındaki Hamming "
  "uzaklığı 4 veya daha az olan görüntüler aynı gruba konur (birleşim-bul / __union-find__ yapısı).")
P("Gruplar sabit tohumla (42) karıştırılır ve sırayla %70 eğitim, %15 doğrulama, %15 test "
  "oranlarına ulaşılana kadar kümelere atanır; bir grubun tüm üyeleri aynı kümeye gider. Bölme "
  "sonrasında check_leakage.py üç kontrol yapar: aynı dosya adı, aynı içerik (MD5) ve çok benzer "
  "görüntü (dHash) farklı kümelerde var mı. Yöntem sentetik bir veri setiyle sınanmıştır: veriye "
  "eklenen 3 birebir kopya ve 1 yeniden sıkıştırılmış kopya doğru gruplanmış, test kümesine "
  "bilerek konan bir kopya sızıntı olarak yakalanmıştır. Gerçek veri setinde bulunan kopya grubu "
  "sayısı 29'dur (toplam 58 görüntü); bölme sonrasında sızıntı kontrolü temiz sonuçlanmıştır.")
P("Bu yöntem birebir veya neredeyse birebir kopyaları yakalar; ancak **aynı aracın farklı "
  "fotoğraflarını** yakalayamaz. Test plakaları etiketlendiğinde 303 plakanın yalnızca 261 farklı "
  "plaka numarasına ait olduğu, yani aynı aracın birden çok fotoğrafının bulunduğu görülmüştür. "
  "Aynı aracın başka fotoğrafları eğitim kümesinde de olabilir. Bu durum test sonuçlarını bir miktar "
  "iyimser gösterebilir; Bölüm 5.7'de ayrıca ele alınmıştır.")

H(2, "4.3. Model Eğitimi")
P("Her iki model de COCO veri setinde ön eğitilmiş ağırlıklardan başlatılarak (transfer öğrenme) "
  "aynı eğitim ve doğrulama kümesiyle eğitilmiştir. Adil karşılaştırma için giriş boyutu ikisinde "
  "de 640×640'tır. Erken durdurma doğrulama kümesindeki başarıya göre yapılır; test kümesi eğitimde "
  "hiç kullanılmaz. Eğitim parametreleri Çizelge 9'da verilmiştir.")
T("Eğitim parametreleri.",
  ["Parametre", "YOLO11n", "RT-DETR-L"],
  [["Başlangıç ağırlığı", "yolo11n.pt (COCO)", "rtdetr-l.pt (COCO)"],
   ["Giriş boyutu", "640 × 640", "640 × 640"],
   ["En fazla epoch", "200", "120"],
   ["Erken durdurma (patience)", "50", "30"],
   ["Batch boyutu", "16", "4 (8 GB GPU belleği nedeniyle)"],
   ["Optimizer", "Ultralytics “auto”", "Ultralytics “auto”"],
   ["Tohum / deterministik", "42 / evet", "42 / evet"],
   ["Tamamlanan epoch", "200 (erken durmadı)", "120 (erken durmadı)"],
   ["Eğitim süresi", "1,6 saat", "3,4 saat"]],
  [5.0, 5.0, 6.0])
F(ROOT / "runs/v2/yolo11n/results.png", "YOLO11n eğitim eğrileri (kayıplar ve doğrulama ölçütleri).")
F(ROOT / "runs/v2/rtdetr-l/results.png", "RT-DETR-L eğitim eğrileri (kayıplar ve doğrulama ölçütleri).")
P("Her iki model de en fazla epoch sayısına kadar eğitilmiş, erken durdurma devreye girmemiştir. "
  "Doğrulama kümesinde en iyi epoch'ta YOLO11n (192. epoch) mAP50 = 0,986 / mAP50-95 = 0,864, "
  "RT-DETR-L (97. epoch) mAP50 = 0,985 / mAP50-95 = 0,877 değerlerine ulaşmıştır. Doğrulama eğrileri son epoch'larda "
  "yatay seyretmektedir; daha uzun eğitimin belirgin bir kazanç sağlaması beklenmez.")

H(2, "4.4. OCR Test Etiketlerinin Hazırlanması")
P("OCR doğruluğunu ölçmek için test kümesindeki her plakanın doğru metni gereklidir. Bunun için "
  "tarayıcıda çalışan bir etiketleme aracı (label_plates.py) yazılmıştır. Araç her plaka kutusunu "
  "%10 kenar payıyla keserek gösterir; etiketleyici doğru metni girer veya plakayı “okunamaz” "
  "olarak işaretler.")
P("Test kümesindeki 303 plakanın metni, geliştirmede kullanılan yapay zekâ asistanı (Claude) "
  "tarafından plaka kesitlerine bakılarak görsel olarak okunmuş; OCR motorlarının tahminleri "
  "etiketleyiciye **gösterilmemiştir**, böylece etiketlerin OCR çıktısına yönlenmesi önlenmiştir. "
  "Ardından her kesitin altına okunan metnin yazıldığı kontrol sayfaları üretilmiş ve ekip "
  "tarafından tek tek kontrol edilmiştir; kontrolde düzeltilmesi gereken etiket bulunmamıştır. Tüm plakalar "
  "okunabilir durumdadır; hiçbiri “okunamaz” olarak işaretlenmemiştir. Bütün etiketler Türk plaka "
  "formatına uymaktadır. 303 plaka 261 farklı plaka numarasına aittir.")

H(2, "4.5. Doğrulama ve Karşılaşılan Sorunlar")
P("Veri gerektirmeyen bileşenler için 17 birim testi yazılmıştır: plaka formatı ayrıştırma ve "
  "düzeltme, iki satırlı plaka okuma sırası, Hough ile eğiklik düzeltme (8° döndürülmüş yapay bir "
  "plakada açının bulunup düzeltilmesi), ön işleme hatları, kenar payının görüntü sınırında "
  "kırpılması ve bozulmalarda etiket dönüşümü. Ayrıca tüm betikler sentetik bir veri setiyle uçtan "
  "uca çalıştırılmıştır. Bu süreçte bulunan ve düzeltilen sorunlar şunlardır:")
B("Kullanılan OpenCV sürümünde Hough fonksiyonunun dönüş dizisi beklenenden farklı boyutta olduğu "
  "için eğiklik düzeltme hata veriyordu; dizi her iki biçimi kabul edecek şekilde düzenlendi.")
B("Format düzeltmesinde maliyet sınırı yokken alakasız yazılar plakaya dönüştürülebiliyordu "
  "(Bölüm 3.5); sınır 2 olarak belirlendi.")
B("PaddleOCR'ın Windows CPU sürümü oneDNN hızlandırmasıyla çalışırken hata veriyordu; bu "
  "hızlandırma kapatıldı.")
B("Arayüzdeki karşılaştırmada ilk çalışan model, GPU'nun ilk kullanım maliyetini üstlendiği için "
  "olduğundan yavaş ölçülüyordu (YOLO11n için 13 ms yerine 113–169 ms). Modeller yüklenirken "
  "farklı görüntü boyutlarıyla ısındırılarak bu yanlılık giderildi.")

# ================================================================ 5. TEST
H(1, "5. TEST VE DOĞRULAMA", page_break=True)
H(2, "5.1. Değerlendirme Ölçütleri")
P("Tespit başarısı için standart nesne tespiti ölçütleri kullanılmıştır. Bir tahmin, gerçek kutuyla "
  "kesişim/birleşim oranı (IoU) eşiğin üzerindeyse doğru pozitif (TP) sayılır:")
EQ("Kesinlik P = TP / (TP + FP)     Duyarlılık R = TP / (TP + FN)     F1 = 2PR / (P + R)")
P("**AP**, kesinlik–duyarlılık eğrisinin altındaki alandır. **mAP50**, IoU eşiği 0,50 iken AP "
  "değeridir ve plakanın bulunup bulunmadığını ölçer. **mAP50-95**, AP'nin 0,50'den 0,95'e kadar "
  "0,05 adımlı on IoU eşiğindeki ortalamasıdır ve kutunun plakaya ne kadar tam oturduğunu da "
  "ölçer. Tek sınıf olduğundan mAP = AP'dir.")
P("Okuma başarısı için iki ölçüt kullanılmıştır. **Plaka doğruluğu**, okunan metnin (boşluksuz) "
  "doğru metinle tam olarak aynı olduğu plakaların oranıdır; tek bir karakter hatası plakayı yanlış "
  "sayar. **Karakter hata oranı** (CER) ise kısmi hataları ölçer:")
EQ("CER = Levenshtein(okunan, doğru) / |doğru|")
P("Levenshtein uzaklığı [23], bir metni diğerine dönüştürmek için gereken en az ekleme, silme ve "
  "değiştirme sayısıdır.")

H(2, "5.2. Deney Protokolü")
B("Tüm sonuçlar, eğitimde ve model seçiminde kullanılmamış **test kümesinde** ölçülmüştür.")
B("Tespit doğruluğu 640×640 girişle, batch = 1 ile ölçülmüştür.")
B("Hız ölçümünde 10 görüntülük ısınma turundan sonra 200 test görüntüsünde görüntü başına "
  "ortalama süre (ön işleme + model + son işleme) alınmıştır. CPU süresi 50 görüntüyle, OCR dahil "
  "uçtan uca süre 100 görüntüyle (EasyOCR, “klasik” ön işleme hattı) ölçülmüştür.")
B("OCR deneylerinde plakalar dedektör çıktısından değil **gerçek kutulardan** kesilmiştir; böylece "
  "tespit hataları OCR sonuçlarını etkilemez ve yalnızca ön işleme ile OCR ölçülür.")
B("Tüm betikler sabit tohumla çalışır; her sonuç tablosu results/ klasöründeki bir CSV dosyasından "
  "alınmıştır.")

H(2, "5.3. Tespit Modellerinin Karşılaştırılması")
T("YOLO11n ve RT-DETR-L'nin test kümesi sonuçları (640×640, batch = 1).",
  ["Ölçüt", "YOLO11n", "RT-DETR-L"],
  [["Kesinlik (P)", "0,990", "0,968"], ["Duyarlılık (R)", "0,992", "0,989"],
   ["F1", "0,991", "0,978"],
   ["mAP50", "0,999", "0,998"], ["mAP50-95", "0,890", "0,902"],
   ["Model içi süre (ms)", "14,9", "32,9"],
   ["GPU uçtan uca (ms / FPS)", "18,0 / 55,6", "32,9 / 30,4"],
   ["CPU uçtan uca (ms / FPS)", "31,9 / 31,3", "364,5 / 2,7"],
   ["OCR dahil (ms / FPS)", "63,0 / 15,9", "85,5 / 11,7"],
   ["Parametre (milyon)", "2,59", "32,81"], ["GFLOPs", "6,5", "109,9"]],
  [6.0, 5.0, 5.0])
F(ROOT / "results/detector_eval/karsilastirma.png", "Test kümesinde doğruluk, süre ve model boyutu.")
P("İki model de test kümesindeki plakaların neredeyse tamamını bulmaktadır (mAP50: 0,999 ve 0,998). "
  "Bu düzeyde mAP50 doymuş olduğundan modeller arasındaki farkı diğer ölçütler gösterir:")
B("**Kutu konumu:** RT-DETR-L'nin mAP50-95 değeri 1,1 puan yüksektir (0,902 – 0,891); yani "
  "kutuları plakaya biraz daha sıkı oturtmaktadır.")
B("**Yanlış alarm:** YOLO11n'nin kesinliği daha yüksektir (0,990 – 0,968). RT-DETR-L, aynı "
  "duyarlılıkta daha fazla yanlış pozitif üretmiştir; bu nedenle F1 değerinde YOLO11n öndedir "
  "(0,991 – 0,978).")
B("**Hız:** GPU'da uçtan uca süre YOLO11n için 18,0 ms (55,6 FPS), RT-DETR-L için 32,9 ms "
  "(30,4 FPS)'dir; YOLO11n 1,8 kat hızlıdır. CPU'da fark 11,4 kata çıkar (31,9 ms – 364,5 ms); "
  "RT-DETR-L CPU'da saniyede 2,7 görüntüyle gerçek zamanlı çalışamaz. OCR eklendiğinde süre her "
  "iki modelde de OCR tarafından belirlenir (15,9 ve 11,7 FPS).")
P("Sonuç olarak RT-DETR-L, 12,7 kat parametre ve 17 kat hesap yükü karşılığında yalnızca kutu "
  "konumunda küçük bir kazanç sağlamış, kesinlikte ve hızda geride kalmıştır. 303 plakalık test "
  "kümesinde 1 puanlık farklar birkaç kutuya karşılık geldiğinden bu küçük farkların genellenebilir "
  "olduğu söylenemez. Tek sınıflı ve görece kolay bu görev için YOLO11n daha uygun seçimdir.")

H(2, "5.4. OCR Ablation Deneyi")
P("Çizelge 11'deki hatlarda ön işleme adımları birikimli olarak eklenmiştir (G, H, I ve J satırları "
  "E hattına alternatif olarak bir adım ekler). Her hat için iki doğruluk verilmiştir: ham OCR çıktısı "
  "ve plaka formatına göre düzeltilmiş çıktı. Değerlendirmeye 303 etiketli plaka katılmıştır. Değerler yüzde olarak verilmiştir.")
T("Ön işleme hatlarına göre plaka doğruluğu (format düzeltmeli / ham).",
  ["Hat", "EasyOCR (izin listesi)", "EasyOCR (serbest)", "PaddleOCR"],
  [['A. Ham kesit', '41,3 / 16,5', '45,5 / 20,1', '89,4 / 16,8'], ['B. + %10 kenar payı', '31,4 / 13,2', '33,7 / 15,8', '77,6 / 7,9'], ['C. + boyut normalizasyonu', '30,4 / 5,6', '31,4 / 6,3', '73,9 / 5,6'], ['D. + gri ton + CLAHE', '33,3 / 6,9', '36,6 / 8,3', '77,9 / 23,1'], ['E. + bilateral filtre', '39,9 / 11,9', '39,3 / 12,9', '87,5 / 41,6'], ['F. E + Otsu', '36,6 / 17,5', '43,2 / 23,4', '94,4 / 81,8'], ['G. E + adaptif eşik', '22,4 / 2,3', '26,7 / 4,3', '92,1 / 81,8'], ['H. E + keskinleştirme', '38,6 / 10,9', '38,0 / 11,9', '85,5 / 42,9'], ['I. Hough eğiklik + E', '41,6 / 12,9', '41,6 / 13,5', '87,5 / 42,6'], ['J. Perspektif + E', '45,9 / 15,5', '44,9 / 16,8', '89,8 / 50,2']],
  [5.6, 3.6, 3.4, 3.4], size=9.5)
F(ROOT / "results/ocr_ablation/ablation.png", "Ön işleme hatlarına göre plaka doğruluğu.")
F(ROOT / "results/ocr_ablation/adimlar_ornek.png", "Örnek plakalarda ön işleme adımlarının çıktısı.")
P("Deneyden çıkan başlıca bulgular şunlardır:")
B("**Motor seçimi en belirleyici etkendir.** PaddleOCR hiçbir ön işleme yapılmadan %89,4 doğruluğa "
  "ulaşırken EasyOCR'ın en iyi sonucu %45,9'dur (izin listeli, J hattı). Bu veri setinde hiçbir ön "
  "işleme adımı iki motor arasındaki farkı kapatamamıştır.")
B("**En iyi hat PaddleOCR + F (Otsu eşikleme)** ile %94,4'tür (CER = 0,070). G hattı (adaptif "
  "eşikleme) %92,1 doğrulukla en düşük karakter hata oranını (CER = 0,034) ve en yüksek format "
  "geçerliliğini (%98,0) vermiştir.")
B("**%10 kenar payı (B) tüm motorlarda doğruluğu düşürmüştür** (PaddleOCR: %89,4 → %77,6). "
  "Kenar payı plakanın altındaki bayi/galeri yazısını da kesite kattığından bu yazı plakanın "
  "devamı gibi okunmaktadır. Eşikleme (F, G) bu ince yazıyı büyük ölçüde sildiği için PaddleOCR'da "
  "en büyük kazancı sağlamıştır (E: %87,5 → F: %94,4).")
B("**Eşikleme EasyOCR'a yaramamıştır:** adaptif eşikleme EasyOCR'ın doğruluğunu %40'tan %22'ye "
  "düşürmüştür. Aynı adımın etkisi motora göre ters yönde olabilmektedir; bu yüzden ön işleme hattı "
  "motorla birlikte seçilmelidir.")
B("**Format düzeltmesi tüm hatlarda en büyük tek kazançtır.** PaddleOCR F hattında ham doğruluk "
  "%81,8'den %94,4'e, A hattında %16,8'den %89,4'e çıkmıştır. A hattındaki büyük fark, PaddleOCR'ın "
  "plakanın solundaki “TR” yazısını da okumasından kaynaklanır; düzeltme adımı bu öneki atar.")
B("**Süre:** EasyOCR (GPU) plaka başına 33–55 ms, PaddleOCR (yalnızca CPU sürümü kurulu) "
  "770–1250 ms sürmektedir. Süreler farklı donanımlarda ölçüldüğünden doğrudan karşılaştırılamaz; "
  "ancak bu kurulumda PaddleOCR gerçek zamanlı video için yavaştır.")
P("PaddleOCR'ın en iyi hatta yaptığı 17 hatanın 15'i, plaka numarası doğru okunduğu hâlde "
  "altındaki bayi yazısının (örn. “06ET8266DOGRUYOLAUTO”) metne eklenmesinden kaynaklanmaktadır; "
  "yalnızca 2 hata gerçek karakter karışıklığıdır (örn. 66LN948 → 56LN9148). EasyOCR'da ise 164 "
  "hatanın 58'i bu türdendir, geri kalanı karakter hatalarıdır.")

H(2, "5.5. Dayanıklılık Testi")
P("Test görüntülerine Çizelge 12'deki bozulmalar üç şiddette uygulanmıştır [16]. Döndürmede "
  "etiketler de aynı açıyla dönüştürülmüştür; yeni etiket, dönen kutunun dört köşesini kapsayan "
  "dik dörtgendir. Bu kutu plakadan biraz geniş olduğu için yüksek açılarda mAP50-95 düşüşünün bir "
  "kısmı etiketten kaynaklanır; bu nedenle döndürmede mAP50 esas alınmalıdır.")
T("Bozulmalar ve şiddet seviyeleri.",
  ["Bozulma", "Parametre", "Seviye 1", "Seviye 2", "Seviye 3"],
  [["Gauss gürültüsü", "Standart sapma (0–255)", "10", "25", "50"],
   ["Gauss bulanıklığı", "Çekirdek boyutu", "5", "11", "21"],
   ["Hareket bulanıklığı", "Yatay çekirdek uzunluğu", "7", "15", "25"],
   ["Düşük ışık", "Parlaklık çarpanı (γ = 1,5 ile)", "0,5", "0,3", "0,15"],
   ["JPEG sıkıştırma", "Kalite", "30", "15", "5"],
   ["Döndürme", "Açı (derece)", "10", "20", "30"]],
  [3.6, 4.6, 2.6, 2.6, 2.6])
T("Bozulmalar altında tespit başarısı (mAP50; temiz test kümesi: YOLO11n 0,999, RT-DETR-L 0,998).",
  ["Bozulma", "YOLO11n S1 / S2 / S3", "RT-DETR-L S1 / S2 / S3"],
  [['Gauss gürültüsü', '0,999 / 0,989 / 0,898', '0,998 / 0,976 / 0,842'], ['Gauss bulanıklığı', '0,999 / 0,999 / 0,969', '0,997 / 0,967 / 0,847'], ['Hareket bulanıklığı', '0,999 / 0,969 / 0,836', '0,986 / 0,910 / 0,775'], ['Düşük ışık', '0,999 / 0,990 / 0,948', '0,996 / 0,987 / 0,941'], ['JPEG sıkıştırma', '0,999 / 0,999 / 0,989', '0,997 / 0,997 / 0,975'], ['Döndürme', '0,977 / 0,238 / 0,000', '0,974 / 0,281 / 0,001']],
  [4.4, 5.8, 5.8])
F(ROOT / "results/robustness/tespit.png", "Bozulma şiddetine göre tespit mAP50.")
T("Bozulmalar altında OCR plaka doğruluğu (%, EasyOCR, format düzeltmeli).",
  ["Bozulma", "Klasik hat S1 / S2 / S3", "Eğiklik düzeltmeli hat S1 / S2 / S3"],
  [['Temiz', '39,9', '38,3'], ['Gauss gürültüsü', '46,2 / 45,2 / 43,6', '38,3 / 30,0 / 32,3'], ['Gauss bulanıklığı', '39,6 / 32,0 / 19,1', '37,3 / 28,4 / 17,5'], ['Hareket bulanıklığı', '27,7 / 8,3 / 1,3', '34,7 / 15,5 / 4,3'], ['Düşük ışık', '30,7 / 28,7 / 13,2', '36,3 / 44,6 / 43,6'], ['JPEG sıkıştırma', '38,6 / 39,6 / 32,3', '40,3 / 35,6 / 30,7'], ['Döndürme', '22,1 / 4,6 / 0,7', '40,6 / 26,4 / 19,8']],
  [4.4, 5.8, 5.8])
F(ROOT / "results/robustness/ocr.png", "Bozulma şiddetine göre OCR plaka doğruluğu.")
P("**Tespit.** JPEG sıkıştırma ve düşük ışık iki modeli de çok az etkilemiştir (en ağır seviyede "
  "mAP50 ≥ 0,94). Gürültü ve bulanıklıkta ağır seviyelerde belirgin düşüş vardır; en zararlı "
  "piksel bozulması hareket bulanıklığıdır (S3: YOLO11n 0,836, RT-DETR-L 0,775). Bu bozulmaların "
  "hepsinde YOLO11n, RT-DETR-L'den daha dayanıklı çıkmıştır; fark özellikle Gauss bulanıklığında "
  "(S3: 0,969 – 0,847) büyüktür. Küçük modelin daha dayanıksız olacağı beklentisi bu veride "
  "doğrulanmamıştır.")
P("**Döndürme** iki modeli de çökertmiştir: 10°'de mAP50 0,97 civarında kalırken 20°'de 0,24–0,28'e, "
  "30°'de sıfıra düşmüştür. Dönüştürülmüş etiketler görüntü üzerine çizilerek kontrol edilmiş ve "
  "etiketlerin doğru olduğu, örnek görüntülerde YOLO11n'nin bu açılarda plakayı hiç bulamadığı görülmüştür. Bunun nedeni "
  "eğitim verisindeki fotoğrafların hemen hepsinin düz çekilmiş olması ve Ultralytics'in varsayılan "
  "veri artırmasında döndürmenin kapalı olmasıdır (degrees = 0). Eğik kamera açısı beklenen "
  "kullanımlarda modelin döndürme artırmasıyla yeniden eğitilmesi gerekir.")
P("**OCR.** Bu deney EasyOCR ile yapılmıştır; temiz plakalarda iki hat da %38–40 doğruluktadır. "
  "Eğiklik düzeltmeli “tam” hat döndürmede belirgin kazanç sağlamıştır: 20°'de %4,6'dan %26,4'e, "
  "30°'de %0,7'den %19,8'e. Sentetik ön denemedeki kadar büyük olmasa da Hough eğiklik düzeltmesinin "
  "gerçek plakalarda da işe yaradığı görülmektedir. Aynı hattaki Otsu eşikleme, düşük ışıkta "
  "doğruluğu korumuştur (S3: %43,6 – klasik hatta %13,2). Buna karşılık gürültüde klasik hat daha "
  "iyidir (S3: %43,6 – %32,3); eşikleme gürültüyü de siyah lekelere dönüştürmektedir. Hareket "
  "bulanıklığı OCR için en zararlı bozulmadır (S3'te iki hat da %5'in altında). Hafif gürültünün "
  "EasyOCR doğruluğunu artırması (%39,9 → %46,2) motorun girdideki küçük değişikliklere karşı "
  "kararsız olduğunu göstermektedir.")

H(2, "5.6. Uçtan Uca Sistem Testi")
P("Bu testte sistemin tüm adımları birlikte çalıştırılmıştır: plakalar gerçek kutulardan değil, "
  "dedektörün bulduğu kutulardan kesilir, ön işlenir, okunur ve format düzeltmesinden geçirilir "
  "(end_to_end_test.py; arayüzün tek görüntü modu). Böylece tespit hataları da sonuca yansır. Her "
  "gerçek plaka, IoU ≥ 0,5 olan en yüksek güvenli tahminle eşlenmiş; eşlenen tahminin okunan "
  "metni etiketle aynıysa plaka doğru okunmuş sayılmıştır. Test kümesindeki 294 görüntü ve 303 "
  "plaka kullanılmıştır. Süreler görüntü başına ortalamadır ve yanlış alarmların okunmasını da içerir.")
T("Uçtan uca sistem sonuçları (test kümesi, 303 plaka).",
  ["Dedektör + OCR (hat)", "Bulunan", "Doğru okunan", "Yanlış alarm", "Tespit / OCR (ms)", "FPS"],
  [["YOLO11n + EasyOCR (klasik)", "302", "150 (%49,5)", "16", "16,9 / 64,7", "12,3"],
   ["RT-DETR-L + EasyOCR (klasik)", "303", "153 (%50,5)", "29", "39,6 / 70,9", "9,1"],
   ["YOLO11n + PaddleOCR (ikili)", "302", "289 (%95,4)", "16", "23,6 / 848,8", "1,1"],
   ["RT-DETR-L + PaddleOCR (ikili)", "303", "285 (%94,1)", "29", "44,3 / 872,4", "1,1"]],
  [5.0, 1.8, 2.6, 2.0, 2.8, 1.4], size=9.5)
P("En iyi yapılandırma YOLO11n + PaddleOCR (“ikili” hat: bilateral filtre ve Otsu eşikleme) ile "
  "%95,4 uçtan uca plaka doğruluğudur. İki dedektör de plakaların neredeyse tamamını bulduğu için "
  "(302–303 / 303) uçtan uca başarıyı belirleyen OCR'dır: aynı dedektörle EasyOCR'dan PaddleOCR'a "
  "geçmek doğruluğu yaklaşık iki katına çıkarmaktadır. RT-DETR-L'nin yanlış alarm sayısı YOLO11n'nin "
  "neredeyse iki katıdır (29 – 16); bu yanlış alarmlar format kontrolünden geçemediği için okunan "
  "plaka listesine girmez, ancak OCR süresini artırır.")
P("Uçtan uca doğruluk, gerçek kutularla yapılan ablation deneyindeki doğruluktan biraz yüksektir "
  "(EasyOCR: %49,5 – %39,9; PaddleOCR: %95,4 – %94,4). Bunun nedeni sistemin OCR güveni 0,3'ün altında "
  "kalan metin parçalarını atmasıdır; ablation deneyinde tüm parçalar kullanılmıştır. Atılan "
  "parçalar çoğunlukla plakanın altındaki küçük bayi yazısıdır ve bu yazı, Bölüm 5.4'te görüldüğü "
  "gibi hataların başlıca kaynağıdır.")
P("Hız açısından EasyOCR ile sistem GPU'da saniyede 9–12 görüntü işleyebilmektedir. PaddleOCR'ın "
  "kurulu CPU sürümüyle bu değer saniyede 1 görüntüye düşer; bu nedenle canlı kamera ve videoda "
  "EasyOCR, doğruluğun öncelikli olduğu fotoğraf işlemede PaddleOCR tercih edilmelidir. Video "
  "modunda OCR her karede değil belirli aralıklarla çalıştırılıp sonuçlar takip kimliği üzerinden "
  "oylandığından, yavaş OCR motorunun etkisi kısmen azaltılabilir.")

H(2, "5.7. Sınırlılıklar")
B("Veri seti tek kaynaktan (araç ilanı fotoğrafları) gelmektedir: araçlar çoğunlukla yakın, "
  "önden/arkadan ve gün ışığında çekilmiştir. Gece, yağmur, uzak mesafe ve hareketli trafik "
  "görüntülerindeki başarı bu sonuçlardan daha düşük olabilir.")
B("Dayanıklılık testindeki bozulmalar yapaydır; gerçek kamera bozulmalarının yaklaşık bir "
  "modelidir.")
B("Kopya kontrolü aynı aracın farklı fotoğraflarını yakalayamaz: test kümesindeki 303 plaka 261 "
  "farklı araca aittir ve aynı araçların başka fotoğrafları eğitim kümesinde de bulunabilir. Tespit "
  "sonuçları bu nedenle bir miktar iyimser olabilir. Bunu ölçmek için eğitim ve doğrulama kümesindeki "
  "plakalar EasyOCR ile okunup test etiketleriyle karşılaştırılmıştır (check_vehicle_overlap.py). "
  "Test plakalarının en az %29'unun (303 plakadan 88'i) numarası eğitim kümesinde de geçmektedir; "
  "eşleşen çiftler görsel olarak kontrol edilmiş ve aynı araç oldukları doğrulanmıştır. Bu ancak bir "
  "alt sınırdır, çünkü OCR eğitim plakalarının yalnızca %74'ünü geçerli biçimde okuyabilmiştir. Bu "
  "örtüşme yalnızca tespit modellerini etkiler; OCR motorları bu veriyle eğitilmediği için OCR "
  "sonuçları örtüşmeden etkilenmez.")
B("OCR etiketleri tek bir etiketleyici tarafından hazırlanıp ekipçe kontrol edilmiştir; tek tük "
  "etiket hatası kalmış olabilir.")
B("Hız ölçümleri bir dizüstü bilgisayar GPU'sunda yapılmıştır; sıcaklık ve güç ayarları "
  "ölçümleri etkileyebilir.")

# ================================================================ 6. SONUÇ
H(1, "6. SONUÇ", page_break=True)
P("Bu çalışmada Türk plakalarını tespit eden, okuyan, videoda takip eden ve sonuçları kaydeden bir "
  "sistem geliştirilmiş; sistemin bileşenleri ölçülebilir deneylerle değerlendirilmiştir. Önceki "
  "sürüme göre yöntem önemli ölçüde iyileştirilmiştir: kopya görüntüleri dikkate alan tekrarlanabilir "
  "bir veri bölme, bağımsız bir test kümesi, eşit koşullarda hız ölçümü ve OCR doğruluğunun etiketli "
  "verilerle ölçülmesi.")
P("Elde edilen başlıca sonuçlar şunlardır:")
B("**Tespit:** İki model de test kümesinde mAP50 ≈ 0,999'a ulaşmıştır. RT-DETR-L kutu konumunda "
  "1,1 puan önde (mAP50-95 0,902 – 0,891), YOLO11n ise kesinlikte önde (0,990 – 0,968), GPU'da 1,8 "
  "kat, CPU'da 11,4 kat hızlı ve bozulmalara daha dayanıklıdır (Bölüm 5.3, 5.5).")
B("**OCR:** En iyi sonuç PaddleOCR + Otsu eşikleme hattıyla %94,4 plaka doğruluğudur; EasyOCR "
  "en fazla %45,9'a ulaşmıştır. Format düzeltmesi en iyi hatta 12,6 puan kazandırmış, kalan "
  "hataların çoğu plaka altındaki bayi yazısının okunmasından kaynaklanmıştır (Bölüm 5.4).")
B("**Dayanıklılık:** Tespitte en zararlı bozulma 20° ve üzeri döndürmedir (eğitimde döndürme "
  "artırması olmadığı için); piksel bozulmaları arasında ise hareket bulanıklığıdır. Hough eğiklik "
  "düzeltmesi, döndürülmüş plakalarda OCR doğruluğunu 20°'de %4,6'dan %26,4'e çıkarmıştır (Bölüm 5.5).")
B("**Sistem:** Tespit ve OCR birlikte çalıştırıldığında en iyi yapılandırma (YOLO11n + PaddleOCR) "
  "test plakalarının %95,4'ünü doğru okumuştur. Gerçek zamanlı kullanım için uygun olan YOLO11n + "
  "EasyOCR yapılandırması saniyede 12,3 görüntü işlemekte, ancak plakaların %49,5'ini doğru "
  "okumaktadır (Bölüm 5.6).")
P("Gelecek çalışmalar olarak şunlar önerilmektedir: gece ve trafik görüntüleriyle veri setinin "
  "genişletilmesi; plaka karakterleri için doğrudan Türk plakalarıyla ince ayar yapılmış bir tanıma "
  "modeli eğitilmesi; modellerin TensorRT veya ONNX ile hızlandırılarak gömülü cihazlarda "
  "denenmesi; döndürme ve bulanıklık içeren veri artırma ile dayanıklılığın artırılması; OCR "
  "çıktısında plaka formatına uyan alt dizinin aranarak bayi yazısı gibi fazladan metnin atılması.")

# ================================================================ KAYNAKLAR
H(1, "KAYNAKLAR", page_break=True)
refs = [
    "S. Durcan, “Turkish License Plate Dataset,” Kaggle. https://www.kaggle.com/datasets/smaildurcan/turkish-license-plate-dataset",
    "G. Jocher ve J. Qiu, “Ultralytics YOLO11,” 2024. https://github.com/ultralytics/ultralytics",
    "Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu ve J. Chen, “DETRs Beat YOLOs on Real-time Object Detection,” __CVPR__, 2024.",
    "N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov ve S. Zagoruyko, “End-to-End Object Detection with Transformers,” __ECCV__, 2020.",
    "Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu ve X. Wang, “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” __ECCV__, 2022.",
    "Y. Baek, B. Lee, D. Han, S. Yun ve H. Lee, “Character Region Awareness for Text Detection,” __CVPR__, 2019.",
    "B. Shi, X. Bai ve C. Yao, “An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition,” __IEEE TPAMI__, 39(11), 2017.",
    "JaidedAI, “EasyOCR: Ready-to-use OCR with 80+ supported languages.” https://github.com/JaidedAI/EasyOCR",
    "PaddlePaddle, “PaddleOCR.” https://github.com/PaddlePaddle/PaddleOCR",
    "N. Otsu, “A Threshold Selection Method from Gray-Level Histograms,” __IEEE Trans. Systems, Man, and Cybernetics__, 9(1), 62–66, 1979.",
    "C. Tomasi ve R. Manduchi, “Bilateral Filtering for Gray and Color Images,” __ICCV__, 1998.",
    "K. Zuiderveld, “Contrast Limited Adaptive Histogram Equalization,” __Graphics Gems IV__, Academic Press, 1994.",
    "J. Canny, “A Computational Approach to Edge Detection,” __IEEE TPAMI__, 8(6), 679–698, 1986.",
    "R. O. Duda ve P. E. Hart, “Use of the Hough Transformation to Detect Lines and Curves in Pictures,” __Communications of the ACM__, 15(1), 11–15, 1972.",
    "J. Matas, C. Galambos ve J. Kittler, “Robust Detection of Lines Using the Progressive Probabilistic Hough Transform,” __Computer Vision and Image Understanding__, 78(1), 2000.",
    "D. Hendrycks ve T. Dietterich, “Benchmarking Neural Network Robustness to Common Corruptions and Perturbations,” __ICLR__, 2019.",
    "R. C. Gonzalez ve R. E. Woods, __Digital Image Processing__, 4. baskı, Pearson, 2018.",
    "R. Laroca, E. Severo, L. A. Zanlorensi, L. S. Oliveira, G. R. Gonçalves, W. R. Schwartz ve D. Menotti, “A Robust Real-Time Automatic License Plate Recognition Based on the YOLO Detector,” __IJCNN__, 2018.",
    "N. Krawetz, “Kind of Like That,” The Hacker Factor Blog, 2013. https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html",
    "A. Abid, A. Abdalla, A. Abid, D. Khan, A. Alfozan ve J. Zou, “Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild,” arXiv:1906.02569, 2019.",
    "Karayolları Trafik Yönetmeliği, tescil plakalarına ilişkin hükümler. T.C. Resmî Gazete. {{madde ve tarih doğrulanmalı}}",
    "H. W. Kuhn, “The Hungarian Method for the Assignment Problem,” __Naval Research Logistics Quarterly__, 2(1–2), 83–97, 1955.",
    "V. I. Levenshtein, “Binary Codes Capable of Correcting Deletions, Insertions, and Reversals,” __Soviet Physics Doklady__, 10(8), 707–710, 1966.",
    "Proje deposu: “Plate-Recognition.” https://github.com/Quilixy/Plate-Recognition",
    "A. Neubeck ve L. Van Gool, “Efficient Non-Maximum Suppression,” __ICPR__, 2006.",
]
for i, r in enumerate(refs, 1):
    p = P(f"[{i}] {r}", align=WD_ALIGN_PARAGRAPH.LEFT, size=11, after=4)
    p.paragraph_format.left_indent = Cm(0.9)
    p.paragraph_format.first_line_indent = Cm(-0.9)

doc.core_properties.title = "Türk Plaka Tanıma - Proje Raporu"
doc.core_properties.author = "Proje ekibi"
doc.save(OUT)
print(f"Kaydedildi: {OUT}  (çizelge: {counters['Çizelge']}, şekil: {counters['Şekil']})")
