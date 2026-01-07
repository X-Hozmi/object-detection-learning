"""
YOLOv8 Object Detection Scripts
Instalasi requirement:
pip install ultralytics opencv-python pillow
"""

import os
from ultralytics import YOLO
import cv2
from pathlib import Path

# ==========================================
# 1. DETEKSI OBJEK PADA VIDEO
# ==========================================
def detect_objects_in_video(video_path, output_path='output_video.mp4', model_path='pre-trained/yolov8n.pt'):
    """
    Mendeteksi objek pada video menggunakan YOLOv8
    
    Args:
        video_path: Path ke file video input
        output_path: Path untuk menyimpan video hasil deteksi
        model_path: Path ke model YOLOv8 (default: yolov8n.pt)
    """
    # Load model YOLOv8
    model = YOLO(f'../models/{model_path}')
    
    # Buka video
    cap = cv2.VideoCapture(video_path)
    
    # Dapatkan properties video
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Memproses video: {video_path}")
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Deteksi objek
        results = model(frame)
        
        # Gambar hasil deteksi pada frame
        annotated_frame = results[0].plot()
        
        # Tulis frame ke output video
        out.write(annotated_frame)
        
        # Tampilkan frame (optional)
        cv2.imshow('YOLOv8 Detection', annotated_frame)
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Frame processed: {frame_count}")
        
        # Tekan 'q' untuk keluar
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"Video selesai diproses! Disimpan di: {output_path}")


# ==========================================
# 2. DETEKSI MACAM-MACAM TANAMAN
# ==========================================
def detect_plants(input_folder='plants_image_input', output_folder='plants_image_output', model_path='trained/plant_model.pt', conf_threshold=0.5):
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
    # Load model custom untuk tanaman
    model = YOLO(f'../models/{model_path}')
    
    # Buat folder output jika belum ada
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Ekstensi file gambar yang didukung
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    
    # Dapatkan semua file gambar di folder
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(input_folder).glob(f'*{ext}'))
        image_files.extend(Path(input_folder).glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"Tidak ada gambar ditemukan di folder: {input_folder}")
        return
    
    print(f"\n=== DETEKSI TANAMAN BATCH ===")
    print(f"Total gambar ditemukan: {len(image_files)}")
    print(f"Output folder: {output_folder}\n")
    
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
        output_path = Path(output_folder) / f"detected_{image_path.name}"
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
    print(f"Hasil disimpan di folder: {output_folder}")
    
    return detection_results

# ==========================================
# 3. DETEKSI ATRIBUT LENGKAP PADA ORANG
# ==========================================
def check_person_attributes(input_folder='person_attributes_image_input', output_folder='person_attributes_image_output', 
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
    if required_attributes is None:
        required_attributes = ['gloves', 'goggles', 'helmet', 'mask', 'shoes']
    
    # Load model YOLOv8 (gunakan model custom untuk PPE/atribut)
    model = YOLO(f'../models/{model_path}')  # Ganti dengan model PPE custom
    
    # Buat folder output jika belum ada
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Ekstensi file gambar yang didukung
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    
    # Dapatkan semua file gambar di folder
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(input_folder).glob(f'*{ext}'))
        image_files.extend(Path(input_folder).glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"Tidak ada gambar ditemukan di folder: {input_folder}")
        return
    
    print(f"\n=== PENGECEKAN ATRIBUT BATCH ===")
    print(f"Total gambar ditemukan: {len(image_files)}")
    print(f"Atribut yang dicek: {required_attributes}")
    print(f"Output folder: {output_folder}\n")
    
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
        output_path = Path(output_folder) / f"checked_{image_path.name}"
        cv2.imwrite(str(output_path), img)
        
        # Simpan hasil ke list
        check_results.append({
            'image': image_path.name,
            'is_complete': is_complete,
            'person_detected': person_detected,
            'detected_attributes': list(detected_attributes.keys()),
            'missing_attributes': list(missing_attributes),
            'output': str(output_path)
        })
    
    # Print summary
    print(f"\n=== RINGKASAN PENGECEKAN ===")
    print(f"Total gambar diproses: {len(check_results)}")
    complete_count = sum(1 for r in check_results if r['is_complete'])
    print(f"Atribut lengkap: {complete_count}/{len(check_results)}")
    print(f"Atribut tidak lengkap: {len(check_results) - complete_count}")
    print(f"Hasil disimpan di folder: {output_folder}")
    
    return check_results

# ==========================================
# CONTOH PENGGUNAAN
# ==========================================
if __name__ == "__main__":
    # 1. Deteksi objek pada video
    detect_objects_in_video('input_video.mp4', 'output_video.mp4', 'bf6_model.pt')
    
    # 2. Deteksi tanaman (perlu model custom)
    # detect_plants()
    
    # 3. Cek atribut lengkap pada orang
    # required = ['helmet', 'vest', 'safety_shoes', 'gloves']
    # check_person_attributes()
    
    print("Script siap digunakan!")
    print("\nCatatan:")
    print("- Untuk deteksi tanaman dan atribut khusus, Anda perlu model YOLOv8 custom")
    print("- Train model custom dengan dataset yang sesuai")
    print("- Uncomment fungsi yang ingin digunakan di bagian __main__")