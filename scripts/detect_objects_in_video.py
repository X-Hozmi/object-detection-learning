from ultralytics import YOLO
import cv2
from pathlib import Path

def detect_objects_in_video(video_path='video/input.mp4', output_path='video/output.mp4', model_path='pre-trained/yolov8n.pt'):
    """
    Mendeteksi objek pada video menggunakan YOLOv8
    
    Args:
        video_path: Path ke file video input
        output_path: Path untuk menyimpan video hasil deteksi
        model_path: Path ke model YOLOv8 (default: yolov8n.pt)
    """
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    
    # Path absolut ke folder-folder yang dibutuhkan
    model_full_path = project_root / 'models' / model_path
    video_input_full_path = project_root / 'object_detection' / video_path
    video_output_full_path = project_root / 'object_detection' / output_path

    if not model_full_path.exists():
        print(f"❌ Model tidak ditemukan: {model_full_path}")
        return
    
    if not video_input_full_path.exists():
        print(f"❌ Video input tidak ditemukan: {video_input_full_path}")
        return
    
    # Load model YOLOv8
    model = YOLO(str(model_full_path))
    
    # Buka video
    cap = cv2.VideoCapture(str(video_input_full_path))
    
    # Dapatkan properties video
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_output_full_path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(video_output_full_path), fourcc, fps, (width, height))
    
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
    
    print(f"Video selesai diproses! Disimpan di: {video_output_full_path}")

if __name__ == "__main__":
    detect_objects_in_video()