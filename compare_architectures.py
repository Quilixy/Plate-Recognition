import os
import shutil
import glob
import random
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import numpy as np
from ultralytics import YOLO, RTDETR

# --- AYARLAR ---
YOLO_PATH = "train11/weights/best.pt"
RTDETR_PATH = "runs/train/rtdetr_fast4/weights/best.pt"
DATA_YAML = "dataset/data.yaml"
TEST_IMAGE_PATH = "dataset/images/val"

def run_comparison():
    # 1. MODELLERİ YÜKLE
    try:
        model_yolo = YOLO(YOLO_PATH)
        model_rtdetr = RTDETR(RTDETR_PATH)
    except Exception as e:
        print(f"Hata: Modeller yüklenemedi -> {e}")
        return

    results_list = []

    # 2. METRİK HESAPLAMA (VAL)
    for model, name in [(model_yolo, "YOLO11 (CNN)"), (model_rtdetr, "RT-DETR (Transformer)")]:
        print(f"Test ediliyor: {name}")
        m = model.val(data=DATA_YAML, split='val', verbose=False)
        
        p, r = m.box.mp, m.box.mr
        results_list.append({
            "Model": name,
            "Precision": p,
            "Recall": r,
            "F1-Score": 2 * (p * r) / (p + r + 1e-6),
            "mAP50": m.box.map50,
            "mAP50-95": m.box.map,
            "Hız (ms)": m.speed['inference']
        })

    # 3. VERİLERİ SAKLA
    df = pd.DataFrame(results_list)
    df.to_csv("karsilastirma.csv", index=False)
    print(df.to_string(index=False))

    # 4. GÖRSEL ANALİZ
    plot_metrics(df)
    visual_comparison(model_yolo, model_rtdetr, TEST_IMAGE_PATH)

def plot_metrics(df):
    
    fig, ax = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('YOLO11 vs RT-DETR Performans Analizi', fontsize=20, fontweight='bold')
    
    models = df["Model"]
    x = np.arange(len(models))
    width = 0.35

    # --- 1. mAP Grafiği (Odaklanmış) ---
    ax[0,0].bar(x - width/2, df["mAP50"], width, label='mAP50', color='#2ecc71')
    ax[0,0].bar(x + width/2, df["mAP50-95"], width, label='mAP50-95', color='#27ae60')
    ax[0,0].set_title("Hassasiyet Başarısı (mAP)")
    ax[0,0].set_xticks(x)
    ax[0,0].set_xticklabels(models)
    ax[0,0].legend()
    # Y eksenini verilere göre daraltma
    map_min = min(df["mAP50"].min(), df["mAP50-95"].min())
    ax[0,0].set_ylim(map_min - 0.02, 1.01) 

    # --- 2. Kalite Metrikleri Grafiği (Detaylı Zoom & Etiketler) ---
    metrics = ["Precision", "Recall", "F1-Score"]
    colors = ['#3498db', '#9b59b6', '#e74c3c']
    markers = ['o', 's', '^']

    for i, metric in enumerate(metrics):
        line = ax[0,1].plot(models, df[metric], marker=markers[i], label=metric, 
                            color=colors[i], linewidth=2, markersize=8)
        
        # Her noktanın üzerine değerini yazma (Minimal farkı görmek için)
        for xi, yi in zip(models, df[metric]):
            ax[0,1].annotate(f'{yi:.4f}', (xi, yi), textcoords="offset points", 
                             xytext=(0,10), ha='center', fontsize=9, fontweight='bold', color=colors[i])

    ax[0,1].set_title("Kalite Metrikleri (Detaylı Görünüm)")
    ax[0,1].legend(loc='lower right')
    ax[0,1].grid(True, linestyle='--', alpha=0.7) # Izgara ekleme
    
    # Y ekseni ölçeklendirme: Verilerin min ve max değerine göre dinamik zoom
    all_vals = df[metrics].values
    val_min, val_max = all_vals.min(), all_vals.max()
    padding = (val_max - val_min) * 0.5 if val_max != val_min else 0.01
    ax[0,1].set_ylim(val_min - padding, val_max + padding)

    # --- 3. Hız Grafiği ---
    bars = ax[1,0].bar(models, df["Hız (ms)"], color=['#34495e', '#16a085'], width=0.5)
    ax[1,0].set_title("Çıkarım Hızı (ms)")
    ax[1,0].set_ylabel("Milisaniye (Düşük İyidir)")
    for bar in bars:
        ax[1,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                     f"{bar.get_height():.2f}ms", ha='center', fontweight='bold')

    # --- 4. Veri Tablosu ---
    ax[1,1].axis('off')
    ax[1,1].set_title("Performans Karşılaştırma Matrisi", pad=20, fontweight='bold')
    the_table = ax[1,1].table(cellText=df.round(4).values, colLabels=df.columns, 
                              loc='center', cellLoc='center')
    the_table.auto_set_font_size(False)
    the_table.set_fontsize(10)
    the_table.scale(1.1, 2)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("akademik_karsilastirma_Yeni.png", dpi=300)
    print("Grafik 'akademik_karsilastirma.png' olarak kaydedildi.")
def visual_comparison(m1, m2, img_dir):
    images = glob.glob(os.path.join(img_dir, "*.jpg"))
    if not images: return
    
    test_img = random.choice(images)
    img1 = m1(test_img, verbose=False)[0].plot()
    img2 = m2(test_img, verbose=False)[0].plot()
    
    h1, w1 = img1.shape[:2]
    img2 = cv2.resize(img2, (w1, h1))
    combined = np.hstack((img1, img2))

    cv2.putText(combined, "YOLO11", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(combined, "RT-DETR", (w1 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imwrite("gorsel_karsilastirma.jpg", combined)

if __name__ == "__main__":
    run_comparison()