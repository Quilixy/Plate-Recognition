from ultralytics import RTDETR
import multiprocessing

def main():
    # RT-DETR-l (Large) modelini indirir ve başlatır
    # Not: Bu model YOLOv11n'den daha büyüktür, eğitimi biraz daha uzun sürebilir.
    model = RTDETR('rtdetr-l.pt') 
    
    # Elindeki dataset/data.yaml dosyasını AYNEN kullanıyoruz.
    # Format dönüşümüne gerek yok, Ultralytics bunu otomatik halleder.
    model.train(
        data='dataset/data.yaml', 
        epochs=25,            # RT-DETR çabuk öğrenir, 30 yeter
        imgsz=480, 
        device=0, 
        project='runs/train', 
        name='rtdetr_fast',
        batch=4,              # <-- EN KRİTİK AYAR
        workers=4,
        patience=5,
        cache=True
    )

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()