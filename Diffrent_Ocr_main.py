import cv2
from paddleocr import PaddleOCR
from ultralytics import YOLO
import numpy as np
from collections import deque, Counter

# 1. MODELLER
print("Modeller yükleniyor... Az kaldı.")
model = YOLO("train11/weights/best.pt")

# PaddleOCR Başlat
ocr = PaddleOCR(lang='en') 

# 2. KAMERA BAŞLATMA
cap = cv2.VideoCapture(0) 

recent_plates = deque(maxlen=5)
stable_plate = "TARANIYOR..." 
frame_count = 0 

print("Sistem hazır. Kolunu yorma, bu sefer çalışacak! :)")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    frame_count += 1 

    # YOLO Tahmini
    results = model.predict(source=frame, conf=0.4, classes=0, verbose=False)
    
    box_color = (0, 0, 255) 

    if len(results) > 0 and results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            
            # Padding (Kenar Boşluğu) - OCR rahat okusun
            h_img, w_img = frame.shape[:2]
            pad = 10 
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w_img, x2 + pad)
            y2 = min(h_img, y2 + pad)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)

            # OCR - Her 5 karede bir
            if frame_count % 5 == 0:
                plate_img = frame[y1:y2, x1:x2]
                plate_img = cv2.resize(plate_img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

                try:
                    result = ocr.ocr(plate_img) 

                    # --- YENİ PARSE MANTIĞI (LOGLARA GÖRE) ---
                    current_text = ""
                    
                    if result:
                        # Sonuç genelde listenin ilk elemanındadır
                        data = result[0] if isinstance(result, list) and len(result) > 0 else result
                        
                        # 1. LOGLARDA GÖRDÜĞÜMÜZ SÖZLÜK YAPISI (Dictionary)
                        if isinstance(data, dict):
                            # 'rec_texts' anahtarını alıyoruz
                            texts = data.get('rec_texts', [])
                            scores = data.get('rec_scores', [])
                            
                            # Yazı ve skorları eşleştirip birleştiriyoruz
                            for text, score in zip(texts, scores):
                                print(f"-> Okunan: {text} | Güven: {score}")
                                if score > 0.4:
                                    current_text += text

                        # 2. ESKİ LİSTE YAPISI (Yedek olarak kalsın)
                        elif isinstance(data, list):
                            for item in data:
                                if len(item) == 2 and isinstance(item[1], tuple):
                                    text, score = item[1]
                                    if score > 0.4:
                                        current_text += text
                        
                    # Yazıyı Temizle ve Kaydet
                    if current_text:
                        clean_text = ''.join(e for e in current_text if e.isalnum())
                        if len(clean_text) > 2:
                            stable_plate = clean_text.upper()
                            box_color = (0, 255, 0) # Yeşil oldu

                except Exception as e:
                    print(f"Hata: {e}")

            # Ekrana Yazı Yazma
            if stable_plate:
                # Yazı arka planı (Okunaklı olsun)
                (w_text, h_text), _ = cv2.getTextSize(stable_plate, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
                cv2.rectangle(frame, (x1, y1 - 40), (x1 + w_text + 10, y1), box_color, -1)
                
                cv2.putText(frame, stable_plate, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    
    cv2.imshow("SONUC EKRANI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()