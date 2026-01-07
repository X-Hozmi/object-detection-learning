import cv2
from ultralytics import YOLO
import numpy as np
from datetime import datetime
import time
import os
import csv
from collections import defaultdict, deque
import torch

class CCTVAnalytics:
    def __init__(self, stream_url, model_path='trained/kendaraan_indonesia_model.pt', target_fps=30):
        self.stream_url = stream_url
        
        # Setup Folder
        for folder in ['evidence', 'analytics', 'heatmaps']:
            if not os.path.exists(f'cctv/{folder}'):
                os.makedirs(f'cctv/{folder}')
        
        # Device Configuration (CUDA/CPU)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
        # Load Model dengan Optimisasi
        print(f"Loading YOLO model: {model_path}...")
        try:
            self.model = YOLO(f'../models/{model_path}')
            print("Custom model loaded successfully")
        except:
            print("⚠️ Model path not found, using standard yolov8n.pt")
            self.model = YOLO(f'../models/pre-trained/yolov8n.pt')
        
        # Set model ke device dengan optimisasi
        self.model.to(self.device)
        if self.device == 'cuda':
            # Warm-up GPU untuk stabilitas
            dummy = torch.zeros((1, 3, 640, 640)).to(self.device)
            _ = self.model.predict(dummy, verbose=False)
            torch.cuda.empty_cache()
        
        # Print semua class names yang tersedia di model
        print("Available classes in model:")
        for idx, name in self.model.names.items():
            print(f"   Class {idx}: {name}")
        print()
        
        # AUTO-DETECT vehicle classes dari model
        self.vehicle_class_names = []
        vehicle_keywords = ['bus', 'car', 'jeep', 'motorbike', 'pickup', 'truck', 'van',
                            'motor', 'motorcycle', 'vehicle', 'mobil', 'sepeda', 'truk', 'bis']
        
        for idx, name in self.model.names.items():
            name_lower = name.lower()
            if any(keyword in name_lower for keyword in vehicle_keywords):
                self.vehicle_class_names.append(name)
                print(f"✓ Detected vehicle class: {name} (ID: {idx})")
        
        # Jika tidak ada yang terdeteksi, gunakan semua class
        if not self.vehicle_class_names:
            print("⚠️ No specific vehicle classes detected, will use all classes")
            self.vehicle_class_names = list(self.model.names.values())
        
        # Setup Zones
        self.zones = [
            {
                'name': 'RHK_Motor_1',
                'color': (0, 255, 0),
                'min_stop_time': 10.0,
                'forbidden_classes': ['bus', 'car', 'jeep', 'pickup', 'truck', 'van'],
                'coords': np.array([
                    [717, 290], [814, 304], [788, 326], [824, 336], [864, 311], [1031, 336], [943, 504], [652, 446], [652, 446], [546, 318]
                ], np.int32)
            },
            {
                'name': 'VIOLATION_LINE_1',
                'color': (0, 0, 255),
                'min_stop_time': 10.0,
                'forbidden_classes': vehicle_keywords,
                'coords': np.array([
                    [546, 318], [652, 446], [943, 504], [937, 583], [545, 521], [436, 324]
                ], np.int32)
            },
            {
                'name': 'RHK_Motor_2',
                'color': (0, 255, 0),
                'min_stop_time': 10.0,
                'forbidden_classes': ['bus', 'car', 'jeep', 'pickup', 'truck', 'van'],
                'coords': np.array([
                    [2, 272], [210, 310], [50, 404], [4, 359]
                ], np.int32)
            },
            {
                'name': 'VIOLATION_LINE_2',
                'color': (0, 0, 255),
                'min_stop_time': 10.0,
                'forbidden_classes': vehicle_keywords,
                'coords': np.array([
                    [210, 310], [298, 324], [146, 438], [50, 404]
                ], np.int32)
            },
            {
                'name': 'Zebra_Cross',
                'color': (0, 0, 255),
                'min_stop_time': 10.0,
                'forbidden_classes': vehicle_keywords,
                'coords': np.array([
                    [754, 263], [1039, 303], [1031, 336], [717, 290]
                ], np.int32)
            }
        ]
        
        # Line Counting
        self.counting_lines = [
            {
                'name': 'Main_Entry_1',
                'line': [(717, 290), (1031, 336)],
                'color': (255, 255, 0)
            },
            {
                'name': 'Main_Entry_2',
                'line': [(1031, 336), (1114, 315)],
                'color': (255, 255, 0)
            },
            {
                'name': 'Main_Entry_3',
                'line': [(298, 324), (146, 438)],
                'color': (255, 255, 0)
            }
        ]
        
        # Speed Detection Regions
        self.speed_regions = [
            {
                'name': 'Speed_Zone_Main',
                'speed_limit': 60,
                'color': (255, 105, 180),
                'coords': np.array([
                    [4, 359], [545, 521], [937, 583], [1273, 613], [1273, 712], [316, 713], [2, 591]
                ], np.int32)
            },
            {
                'name': 'Speed_Zone_Intersection',
                'speed_limit': 30,
                'color': (255, 0, 255),
                'coords': np.array([
                    [1039, 303], [1114, 315], [1274, 420], [1271, 533], [943, 504]
                ], np.int32)
            },
        ]
        
        # Data Management
        self.current_hour = datetime.now().hour
        self.csv_file = 'cctv/analytics/traffic_log.csv'
        self.initialize_csv()
        
        # State Management
        self.counted_ids = {}
        self.zone_counters = {}
        self.stop_timers = {zone['name']: {} for zone in self.zones}
        self.alerted_ids = {zone['name']: set() for zone in self.zones}
        
        # Speed Tracking
        self.speed_data = {}
        self.speed_violations = {}
        for region in self.speed_regions:
            self.speed_violations[region['name']] = set()
        
        # KALIBRASI PIXEL-TO-METER
        self.PIXEL_TO_METER = 25
        
        # Line Crossing Tracking
        self.line_crossed_ids = {line['name']: set() for line in self.counting_lines}
        self.line_counters = {line['name']: defaultdict(int) for line in self.counting_lines}
        
        # Heatmap Data
        self.heatmap_data = np.zeros((720, 1280), dtype=np.float32)
        self.heatmap_frames = 0
        self.save_heatmap_interval = 3600
        
        # Track history
        self.track_history = defaultdict(lambda: deque(maxlen=15))
        
        # Performance Metrics
        self.fps_history = deque(maxlen=30)
        
        # Detection Statistics
        self.detection_stats = defaultdict(int)
        
        # FPS LIMITER
        self.target_fps = target_fps
        if self.target_fps > 0:
            self.frame_time_target = 1.0 / self.target_fps
        else:
            self.frame_time_target = 0
        
        self.reset_counters()

    def normalize_class_name(self, class_name):
        """Normalisasi nama class untuk handling berbagai format"""
        class_name = class_name.lower()
        
        mappings = {
            'motorbike': 'motorcycle',
            'sepeda_motor': 'motorcycle',
            'motor': 'motorcycle',
            'mobil': 'car',
            'truk': 'truck',
            'bis': 'bus'
        }
        
        return mappings.get(class_name, class_name)

    def initialize_csv(self):
        if not os.path.exists(self.csv_file):
            with open(self.csv_file, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'Date', 'Time_Start', 'Time_End', 'Zone_Name', 
                    'Vehicle_Type', 'Count', 'Speed_Violations', 
                    'Stop_Violations', 'Line_Crossings'
                ])

    def reset_counters(self):
        self.counted_ids = {}
        for zone in self.zones:
            self.zone_counters[zone['name']] = {}
        self.speed_violations_count = defaultdict(int)
        self.stop_violations_count = defaultdict(int)

    def save_log(self):
        now = datetime.now()
        prev_hour = self.current_hour
        date_str = now.strftime("%Y-%m-%d")
        time_start = f"{prev_hour:02d}:00"
        time_end = f"{prev_hour:02d}:59"
        
        print(f"\n[LOG] Saving enhanced data for hour {time_start}...")
        print(f"[STATS] Detection statistics: {dict(self.detection_stats)}")
        
        with open(self.csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            for zone_name, vehicles in self.zone_counters.items():
                for v_type, count in vehicles.items():
                    writer.writerow([
                        date_str, time_start, time_end, zone_name, v_type, count,
                        self.speed_violations_count[v_type],
                        self.stop_violations_count[zone_name],
                        sum(self.line_counters[line['name']][v_type] 
                            for line in self.counting_lines)
                    ])

    def check_time_shift(self):
        now_hour = datetime.now().hour
        if now_hour != self.current_hour:
            self.save_log()
            self.save_heatmap()
            self.reset_counters()
            self.current_hour = now_hour

    def calculate_speed(self, track_id, current_pos, current_time):
        """Estimasi kecepatan dengan buffer dinamis"""
        # Jika FPS ~30, maxlen 60 berarti menyimpan history 2 detik.
        if track_id not in self.speed_data:
            self.speed_data[track_id] = deque(maxlen=60) 
        
        self.speed_data[track_id].append((current_time, current_pos))
        
        # Minimal data points
        if len(self.speed_data[track_id]) >= 5:
            # Ambil data terbaru
            t2, pos2 = self.speed_data[track_id][-1]
            
            # Cari data lama yang selisih waktunya minimal 0.5 detik
            found_prev = False
            t1, pos1 = 0, (0,0)
            
            # Loop mundur dari data paling lama
            for i in range(len(self.speed_data[track_id])):
                t_check, pos_check = self.speed_data[track_id][i]
                if t2 - t_check >= 0.5: # Syarat minimal durasi 0.5 detik
                    t1, pos1 = t_check, pos_check
                    found_prev = True
                    break # Ketemu titik yang pas, stop loop
            
            # Jika belum ketemu data yang > 0.5 detik (misal baru tracking), 
            # gunakan data paling awal yang ada, TAPI pastikan selisihnya tidak terlalu kecil
            if not found_prev:
                t1, pos1 = self.speed_data[track_id][0]
            
            pixel_distance = np.sqrt((pos2[0] - pos1[0])**2 + (pos2[1] - pos1[1])**2)
            time_diff = t2 - t1
            
            # Ubah threshold time_diff jadi lebih kecil sedikit untuk toleransi
            if time_diff > 0.3:  
                meter_distance = pixel_distance / self.PIXEL_TO_METER
                speed_mps = meter_distance / time_diff
                speed_kmh = speed_mps * 3.6
                
                # Filtering noise kecepatan rendah & tinggi
                if speed_kmh < 3: return 0 # Filter diam
                speed_kmh = max(5, min(120, speed_kmh))
                return speed_kmh
        
        return None

    def check_line_crossing(self, track_id, prev_pos, curr_pos, line_coords, class_name, line_name):
        """Deteksi crossing garis virtual"""
        if prev_pos is None:
            return False
        
        line_start, line_end = line_coords
        
        def ccw(A, B, C):
            return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])
        
        def intersect(A, B, C, D):
            return ccw(A,C,D) != ccw(B,C,D) and ccw(A,B,C) != ccw(A,B,D)
        
        if intersect(prev_pos, curr_pos, line_start, line_end):
            if track_id not in self.line_crossed_ids[line_name]:
                self.line_crossed_ids[line_name].add(track_id)
                self.line_counters[line_name][class_name] += 1
                return True
        
        return False

    def update_heatmap(self, cx, cy):
        """Update heatmap dengan posisi kendaraan"""
        cv2.circle(self.heatmap_data, (cx, cy), 20, 1, -1)
        self.heatmap_frames += 1

    def save_heatmap(self):
        """Save heatmap setiap interval"""
        if self.heatmap_frames > 0:
            normalized = cv2.normalize(self.heatmap_data, None, 0, 255, cv2.NORM_MINMAX)
            heatmap_color = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_JET)
            
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            filename = f"cctv/heatmaps/traffic_heatmap_{timestamp}.jpg"
            cv2.imwrite(filename, heatmap_color)
            print(f"📊 Heatmap saved: {filename}")
            
            self.heatmap_data = np.zeros((720, 1280), dtype=np.float32)
            self.heatmap_frames = 0

    def capture_evidence(self, frame, zone_name, class_name, track_id, duration, violation_type="STOP"):
        """Evidence capture"""
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"cctv/evidence/{violation_type}_{zone_name}_{class_name}_{timestamp}_ID{track_id}.jpg"
        
        evidence_img = frame.copy()
        
        if violation_type == "STOP":
            text = f"VIOLATION: STOPPED {duration:.1f}s"
        elif violation_type == "SPEED":
            text = f"VIOLATION: SPEEDING {duration:.1f} km/h"
        
        cv2.putText(evidence_img, text, (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(evidence_img, f"ZONE: {zone_name} | TYPE: {class_name}", (50, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        cv2.imwrite(filename, evidence_img)
        print(f"🚨 {violation_type} ALERT: {class_name} in {zone_name}. Evidence saved!")

    def process_frame(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            verbose=False,
            conf=0.3,
            iou=0.45,
            tracker="bytetrack.yaml",
            device=self.device,
            half=True if self.device == 'cuda' else False,
            agnostic_nms=True,
            max_det=100,
            classes=None,
            imgsz=640
        )
        
        annotated_frame = frame.copy()
        current_frame_ids_in_zone = {z['name']: set() for z in self.zones}
        
        # Draw zones
        for zone in self.zones:
            cv2.polylines(annotated_frame, [zone['coords']], True, zone['color'], 2)
            cv2.putText(annotated_frame, zone['name'], 
                       (zone['coords'][0][0], zone['coords'][0][1]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, zone['color'], 2)
        
        # Draw counting lines
        for line in self.counting_lines:
            cv2.line(annotated_frame, line['line'][0], line['line'][1], line['color'], 3)
            cv2.putText(annotated_frame, f"{line['name']}: {sum(self.line_counters[line['name']].values())}", 
                       (line['line'][0][0], line['line'][0][1]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, line['color'], 2)
        
        # Draw speed regions
        for region in self.speed_regions:
            cv2.polylines(annotated_frame, [region['coords']], True, region['color'], 2)
            cv2.putText(annotated_frame, f"{region['name']} (<{region['speed_limit']} km/h)", 
                       (region['coords'][0][0], region['coords'][0][1]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, region['color'], 2)
        
        # Process detections
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            clss = results[0].boxes.cls.cpu().tolist()
            confidences = results[0].boxes.conf.cpu().numpy()
            
            for box, track_id, cls, conf in zip(boxes, track_ids, clss, confidences):
                class_name = self.model.names[int(cls)]
                original_class = class_name
                class_name = self.normalize_class_name(class_name)
                
                self.detection_stats[original_class] += 1
                
                cx = int((box[0] + box[2]) / 2)
                cy = int(box[3])
                current_pos = (cx, cy)
                current_time = time.time()
                
                # Update heatmap
                self.update_heatmap(cx, cy)
                
                # Track history
                prev_pos = self.track_history[track_id][-1] if len(self.track_history[track_id]) > 0 else None
                self.track_history[track_id].append(current_pos)
                
                # Draw trajectory
                points = np.array(list(self.track_history[track_id]), dtype=np.int32)
                if len(points) > 1:
                    cv2.polylines(annotated_frame, [points], False, (0, 255, 255), 1)
                
                # Speed estimation dengan kalibrasi FIXED
                speed = self.calculate_speed(track_id, current_pos, current_time)
                
                if speed is not None:
                    for region in self.speed_regions:
                        if cv2.pointPolygonTest(region['coords'], current_pos, False) >= 0:
                            region_name = region['name']
                            speed_limit = region['speed_limit']
                            
                            if speed > speed_limit and track_id not in self.speed_violations[region_name]:
                                self.capture_evidence(annotated_frame, region_name, class_name, track_id, speed, "SPEED")
                                self.speed_violations[region_name].add(track_id)
                                self.speed_violations_count[class_name] += 1
                            
                            speed_color = (0, 255, 0) if speed <= speed_limit else (0, 0, 255)
                            cv2.putText(annotated_frame, f"{speed:.1f} km/h", (cx-30, cy-30),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, speed_color, 2)
                            break
                
                # Line crossing detection
                for line in self.counting_lines:
                    self.check_line_crossing(track_id, prev_pos, current_pos, 
                                            line['line'], class_name, line['name'])
                
                # Zone violation detection
                for zone in self.zones:
                    zone_name = zone['name']
                    
                    if cv2.pointPolygonTest(zone['coords'], (cx, cy), False) >= 0:
                        self.update_volume_count(zone_name, class_name, track_id)
                        current_frame_ids_in_zone[zone_name].add(track_id)
                        
                        if track_id not in self.stop_timers[zone_name]:
                            self.stop_timers[zone_name][track_id] = time.time()
                        
                        duration = time.time() - self.stop_timers[zone_name][track_id]
                        
                        is_forbidden = class_name in zone['forbidden_classes']
                        time_limit_reached = duration >= zone['min_stop_time']
                        already_alerted = track_id in self.alerted_ids[zone_name]
                        
                        if is_forbidden:
                            label_color = (0, 165, 255) if not time_limit_reached else (0, 0, 255)
                            cv2.putText(annotated_frame, f"{duration:.1f}s", (cx, cy-10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_color, 2)
                        
                        if is_forbidden and time_limit_reached and not already_alerted:
                            self.capture_evidence(annotated_frame, zone_name, class_name, track_id, duration)
                            self.alerted_ids[zone_name].add(track_id)
                            self.stop_violations_count[zone_name] += 1
                            cv2.rectangle(annotated_frame, (int(box[0]), int(box[1])),
                                        (int(box[2]), int(box[3])), (0, 0, 255), 4)
                
                # Draw bounding box
                box_colors = {
                    'motorcycle': (0, 255, 0),
                    'car': (255, 0, 0),
                    'truck': (0, 165, 255),
                    'bus': (147, 20, 255)
                }
                box_color = box_colors.get(class_name, (255, 255, 255))
                
                cv2.rectangle(annotated_frame, (int(box[0]), int(box[1])),
                            (int(box[2]), int(box[3])), box_color, 2)
                cv2.putText(annotated_frame, f"{original_class} {conf:.2f}", 
                           (int(box[0]), int(box[1])-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)
        
        # Cleanup timers
        for zone in self.zones:
            zone_name = zone['name']
            tracked_in_timer = list(self.stop_timers[zone_name].keys())
            for tid in tracked_in_timer:
                if tid not in current_frame_ids_in_zone[zone_name]:
                    del self.stop_timers[zone_name][tid]
        
        return annotated_frame

    def update_volume_count(self, zone_name, class_name, track_id):
        """Volume counting logic"""
        zone_tracking_key = f"{zone_name}_{class_name}"
        if zone_tracking_key not in self.counted_ids:
            self.counted_ids[zone_tracking_key] = set()
        
        if track_id not in self.counted_ids[zone_tracking_key]:
            self.counted_ids[zone_tracking_key].add(track_id)
            if class_name not in self.zone_counters[zone_name]:
                self.zone_counters[zone_name][class_name] = 0
            self.zone_counters[zone_name][class_name] += 1

    def run(self):
        cap = cv2.VideoCapture(self.stream_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        print("\n" + "="*60)
        print("ETLE System Started")
        print("="*60)
        print(f"Device: {self.device.upper()}")
        print(f"Model: {self.model.model_name if hasattr(self.model, 'model_name') else 'YOLOv8'}")
        print(f"Speed Calibration: {self.PIXEL_TO_METER:.1f} pixels/meter")
        print(f"Target FPS Limit: {self.target_fps if self.target_fps > 0 else 'Unlimited'}")
        print(f"Features: Speed Detection, Line Counting, Heatmap, Trajectory")
        print("="*60 + "\n")
        
        frame_count = 0
        
        while True:
            # Mulai timer untuk FPS limiter
            frame_start_time = time.time()
            
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Stream disconnected, reconnecting...")
                cap.release()
                time.sleep(2)
                cap = cv2.VideoCapture(self.stream_url)
                # cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                continue
            
            frame = cv2.resize(frame, (1280, 720))
            self.check_time_shift()
            
            # Process frame
            processed_frame = self.process_frame(frame)
            
            # FPS calculation
            frame_process_time = time.time() - frame_start_time
            current_fps = 1.0 / frame_process_time if frame_process_time > 0 else 0
            self.fps_history.append(current_fps)
            avg_fps = sum(self.fps_history) / len(self.fps_history)
            
            # Display info
            cv2.putText(processed_frame, f"FPS: {avg_fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(processed_frame, f"Device: {self.device.upper()}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow("ETLE Violation System", processed_frame)
            
            # FPS LIMITER
            if self.target_fps > 0:
                elapsed = time.time() - frame_start_time
                sleep_time = self.frame_time_target - elapsed
                
                if sleep_time > 0:
                    time.sleep(sleep_time)
            
            # GPU cache cleanup setiap 100 frame
            frame_count += 1
            if self.device == 'cuda' and frame_count % 100 == 0:
                torch.cuda.empty_cache()
            
            # waitKey untuk FPS control
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.save_log()
                self.save_heatmap()
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    STREAM_URL = "https://eofficev2.bekasikota.go.id/backupcctv/m3/Dishub_Simpang_Poncol_1_.m3u8"
    app = CCTVAnalytics(STREAM_URL)
    app.run()