import cv2
import easyocr
from ultralytics import YOLO,RTDETR
import numpy as np
from collections import deque, Counter

# YOLO modelini yükle (kendi eğittiğin model dosyası)
model = YOLO("train11/weights/best.pt")
#model = RTDETR("runs/train/rtdetr_fast4/weights/best.pt")

# EasyOCR
reader = easyocr.Reader(['en'])

# Kamera başlat
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Kamera açılamadı.")
    exit()

# Kararlı plaka tanıma için buffer
recent_plates = deque(maxlen=10)
stable_plate = ""

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kamera görüntüsü alınamadı.")
        break

    # YOLO ile plaka tespiti
    results = model.predict(source=frame, conf=0.5, classes=0, verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        plate_img = frame[y1:y2, x1:x2]

        if plate_img.size == 0:
            continue

        # Görüntü iyileştirme
        # 1. Resmi daha çok büyüt (OCR küçük yazıları sevmez)
        plate_img = cv2.resize(plate_img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)

# 2. Griye çevir
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

# 3. Gürültü temizleme (Telefondaki piksellenmeyi azaltır)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)

# 4. Threshold (Siyah-Beyaz ayrımı)
# Otsu yöntemi genelde plakada daha iyi sonuç verir
        ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# 5. Opsiyonel: Harfleri kalınlaştır (Eğer silik çıkıyorsa)
        kernel = np.ones((1,1), np.uint8) # Gerekirse (2,2) yap
        thresh = cv2.dilate(thresh, kernel, iterations=1)

# OCR Kısmını da güncelle (Daha detaylı okuma için)
# paragraph=False: Satır satır değil kelime kelime bak demek.
# width_ths: Harfler arası boşluk toleransı.
        ocr_result = reader.readtext(thresh, paragraph=False, width_ths=0.8) 

# Sonuçları birleştirirken boşluk ekleyerek birleştir
        plate_text = " ".join([text for (_, text, prob) in ocr_result if prob > 0.3])
        

        # OCR işlemi
        ocr_result = reader.readtext(thresh, paragraph=False, width_ths=0.7)
        sorted_text = sorted(ocr_result, key=lambda x: x[0][0][0])
        plate_text = "".join([text for (_, text, prob) in sorted_text if prob > 0.8])

        # Kararlılık filtresi
        if plate_text:
            recent_plates.append(plate_text)
            most_common = Counter(recent_plates).most_common(1)[0]
            if most_common[1] >= 3:  # En az 3 kez arka arkaya aynıysa
                stable_plate = most_common[0]

        # Plaka çerçevesi
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

        # Yazı için konum ve arka plan kutusu
        text_position = (x1, y1 - 15)
        text_size, _ = cv2.getTextSize(stable_plate, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
        text_w, text_h = text_size
        cv2.rectangle(frame, (text_position[0] - 5, text_position[1] - text_h - 10),
                      (text_position[0] + text_w + 5, text_position[1] + 10),
                      (0, 0, 0), -1)

        # Plaka yazısı
        cv2.putText(frame, stable_plate, text_position,
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

    # Ekranı sığdır
    max_width = 1200
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    cv2.namedWindow("Plate Detection", cv2.WINDOW_NORMAL) #kamera penceresini tam ekran yapar
    # Görüntüyü göster
    cv2.imshow("Plate Detection", frame)

    # Çıkış: 'q' tuşu
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Temizlik
cap.release()
cv2.destroyAllWindows()
