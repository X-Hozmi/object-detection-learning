import os
from ultralytics import YOLO
import cv2
from pathlib import Path

def check_person_attributes(input_folder='ppe/input', output_folder='ppe/output', 
                           model_path='trained/ppe_model.pt', required_attributes=None):
    """
    Mengecek apakah orang memiliki atribut lengkap (helm, rompi, dll) dari folder gambar
    
    Args:
        input_folder: Path ke folder berisi gambar-gambar
        output_folder: Path folder untuk menyimpan hasil deteksi
        model_path: Path ke model YOLOv8 (gunakan model PPE custom)
        required_attributes: List atribut yang harus ada, 
                           contoh: ['helmet', 'vest', 'gloves']
    
    Note:
        Untuk deteksi atribut spesifik, Anda perlu:
        1. Model custom yang di-train dengan dataset PPE (Personal Protective Equipment)
        2. Atau menggunakan model pose estimation + object detection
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
    
    if required_attributes is None:
        required_attributes = ['gloves', 'goggles', 'helmet', 'mask', 'shoes']
    
    # Load model YOLOv8 (gunakan model custom untuk PPE/atribut)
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
    
    print(f"\n=== PENGECEKAN ATRIBUT BATCH ===")
    print(f"Total gambar ditemukan: {len(image_files)}")
    print(f"Atribut yang dicek: {required_attributes}")
    print(f"Output folder: {output_full_path}\n")
    
    # Proses setiap gambar
    check_results = []
    
    for idx, image_path in enumerate(image_files, 1):
        print(f"[{idx}/{len(image_files)}] Memproses: {image_path.name}")
        
        # Baca gambar
        img = cv2.imread(str(image_path))
        
        if img is None:
            print(f"  ⚠ Gagal membaca gambar, skip...")
            continue
        
        # Deteksi objek
        results = model(img)
        
        # Dictionary untuk menyimpan atribut yang terdeteksi
        detected_attributes = {}
        person_detected = False
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                class_name = model.names[cls]
                conf = box.conf[0]
                
                # Cek apakah ada orang
                if class_name == 'person':
                    person_detected = True
                
                # Simpan atribut yang terdeteksi
                if class_name in required_attributes:
                    detected_attributes[class_name] = {
                        'confidence': float(conf),
                        'bbox': box.xyxy[0].tolist()
                    }
                
                # Gambar bounding box
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                color = (0, 255, 0) if class_name in required_attributes else (255, 0, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                label = f'{class_name} {conf:.2f}'
                cv2.putText(img, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Cek kelengkapan atribut
        missing_attributes = set(required_attributes) - set(detected_attributes.keys())
        is_complete = len(missing_attributes) == 0 and person_detected
        
        # Tampilkan hasil di gambar
        status_text = "LENGKAP ✓" if is_complete else "TIDAK LENGKAP ✗"
        status_color = (0, 255, 0) if is_complete else (0, 0, 255)
        
        cv2.putText(img, status_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        
        # Info atribut
        y_offset = 70
        cv2.putText(img, "Atribut Terdeteksi:", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        for attr in required_attributes:
            y_offset += 25
            status = "✓" if attr in detected_attributes else "✗"
            color = (0, 255, 0) if attr in detected_attributes else (0, 0, 255)
            cv2.putText(img, f"{status} {attr}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Print hasil untuk gambar ini
        print(f"  Status: {status_text}")
        print(f"  Orang terdeteksi: {person_detected}")
        print(f"  Atribut terdeteksi: {list(detected_attributes.keys())}")
        if missing_attributes:
            print(f"  Atribut hilang: {list(missing_attributes)}")
        
        # Simpan hasil
        output_full_path = output_full_path / f"checked_{image_path.name}"
        cv2.imwrite(str(output_full_path), img)
        
        # Simpan hasil ke list
        check_results.append({
            'image': image_path.name,
            'is_complete': is_complete,
            'person_detected': person_detected,
            'detected_attributes': list(detected_attributes.keys()),
            'missing_attributes': list(missing_attributes),
            'output': str(output_full_path)
        })
    
    # Print summary
    print(f"\n=== RINGKASAN PENGECEKAN ===")
    print(f"Total gambar diproses: {len(check_results)}")
    complete_count = sum(1 for r in check_results if r['is_complete'])
    print(f"Atribut lengkap: {complete_count}/{len(check_results)}")
    print(f"Atribut tidak lengkap: {len(check_results) - complete_count}")
    print(f"Hasil disimpan di folder: {output_full_path}")
    
    return check_results

if __name__ == "__main__":
    required = ['helmet', 'vest', 'safety_shoes', 'gloves']
    check_person_attributes(required)