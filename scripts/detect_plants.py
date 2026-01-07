from ultralytics import YOLO
import cv2
from pathlib import Path

def detect_plants(input_folder='plants/input', output_folder='plants/output', model_path='trained/plant_model.pt', conf_threshold=0.5):
    """
    Mendeteksi berbagai jenis tanaman dari folder gambar menggunakan YOLOv8
    
    Args:
        input_folder: Path ke folder berisi gambar-gambar tanaman
        output_folder: Path folder untuk menyimpan hasil deteksi
        model_path: Path ke model YOLOv8 yang sudah di-train untuk tanaman
        conf_threshold: Threshold confidence minimum
    
    Note:
        Anda perlu melatih model custom dengan dataset tanaman terlebih dahulu
        atau menggunakan model pre-trained khusus tanaman
    """
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    
    # Path absolut ke folder-folder yang dibutuhkan
    model_full_path = project_root / 'models' / model_path
    input_full_path = project_root / 'object_detection' / input_folder
    output_full_path = project_root / 'object_detection' / output_folder

    if not model_full_path.exists():
        print(f"❌ Model tidak ditemukan: {model_full_path}")
        return
    
    # Load model custom untuk tanaman
    model = YOLO(str(model_full_path))
    
    # Buat folder output jika belum ada
    output_full_path.mkdir(parents=True, exist_ok=True)
    
    # Ekstensi file gambar yang didukung
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    
    # Dapatkan semua file gambar di folder
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_full_path.glob(f'*{ext}'))
        image_files.extend(input_full_path.glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"❌ Tidak ada gambar ditemukan di folder: {input_full_path}")
        return
    
    print(f"\n=== DETEKSI TANAMAN BATCH ===")
    print(f"Total gambar ditemukan: {len(image_files)}")
    print(f"Output folder: {output_full_path}\n")
    
    # Proses setiap gambar
    detection_results = []
    
    for idx, image_path in enumerate(image_files, 1):
        print(f"[{idx}/{len(image_files)}] Memproses: {image_path.name}")
        
        # Baca gambar
        img = cv2.imread(str(image_path))
        
        if img is None:
            print(f"  ⚠ Gagal membaca gambar, skip...")
            continue
        
        # Deteksi tanaman
        results = model(img, conf=conf_threshold)
        
        # Variabel untuk tracking deteksi
        plants_found = []
        
        # Ambil hasil deteksi
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Koordinat bounding box
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Confidence dan class
                conf = box.conf[0]
                cls = int(box.cls[0])
                class_name = model.names[cls]
                
                # Simpan info deteksi
                plants_found.append({
                    'class': class_name,
                    'confidence': float(conf)
                })
                
                # Gambar bounding box
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Tulis label
                label = f'{class_name} {conf:.2f}'
                cv2.putText(img, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Print hasil deteksi untuk gambar ini
        if plants_found:
            print(f"  ✓ Terdeteksi {len(plants_found)} tanaman:")
            for plant in plants_found:
                print(f"    - {plant['class']} ({plant['confidence']:.2f})")
        else:
            print(f"  ✗ Tidak ada tanaman terdeteksi")
        
        # Simpan hasil
        output_path = output_full_path / f"detected_{image_path.name}"
        cv2.imwrite(str(output_path), img)
        
        # Simpan hasil ke list
        detection_results.append({
            'image': image_path.name,
            'plants': plants_found,
            'output': str(output_path)
        })
    
    # Print summary
    print(f"\n=== RINGKASAN DETEKSI ===")
    print(f"Total gambar diproses: {len(detection_results)}")
    total_plants = sum(len(r['plants']) for r in detection_results)
    print(f"Total tanaman terdeteksi: {total_plants}")
    print(f"Hasil disimpan di folder: {output_full_path}")
    
    return detection_results

if __name__ == "__main__":
    detect_plants()