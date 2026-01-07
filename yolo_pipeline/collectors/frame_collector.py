import cv2
import os
import time
from pathlib import Path
from .detect_source import detect_source_type
from .youtube_utils import get_youtube_stream_url

def collect_frames_from_source(source, output_dir, num_frames=500, interval=30, 
                                skip_similar=False, similarity_threshold=0.95):
    """
    Collect frames dari berbagai sumber video (CCTV/YouTube/Local)
    
    Args:
        source: URL CCTV/YouTube atau path video lokal
        output_dir: Folder output untuk menyimpan frames
        num_frames: Jumlah frame yang ingin dikumpulkan
        interval: Interval frame (ambil 1 frame setiap N frame)
        skip_similar: Skip frame yang terlalu mirip (untuk CCTV statis)
        similarity_threshold: Threshold similarity (0-1)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Deteksi tipe source
    source_type = detect_source_type(source)
    print(f"Detected source type: {source_type}")
    
    # Handle YouTube
    if source_type == 'youtube':
        print("Processing YouTube video...")
        stream_url = get_youtube_stream_url(source)
        if stream_url is None:
            print("Failed to get YouTube stream URL")
            return
        video_source = stream_url
    else:
        video_source = source
    
    # Open video
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Failed to open source: {source}")
        return
    
    # Get video info
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"\nVideo Info:")
    print(f"  Total frames: {total_frames if total_frames > 0 else 'Unknown (live stream)'}")
    print(f"  FPS: {fps}")
    print(f"  Resolution: {width}x{height}")
    print(f"\nCollecting {num_frames} frames (interval: {interval})...")
    
    collected = 0
    frame_count = 0
    prev_frame = None
    skipped_similar = 0
    
    while collected < num_frames:
        ret, frame = cap.read()
        if not ret:
            if source_type == 'local' or source_type == 'youtube':
                print("\nReached end of video")
                break
            else:
                # Try reconnect for live stream
                print("\nConnection lost, trying to reconnect...")
                cap.release()
                import time
                time.sleep(2)
                cap = cv2.VideoCapture(video_source)
                if not cap.isOpened():
                    print("Reconnection failed")
                    break
                continue
        
        frame_count += 1
        
        # Ambil frame setiap interval
        if frame_count % interval == 0:
            
            # Check similarity with previous frame (optional)
            save_frame = True
            if skip_similar and prev_frame is not None:
                # Calculate similarity using histogram
                hist1 = cv2.calcHist([prev_frame], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
                hist2 = cv2.calcHist([frame], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
                hist1 = cv2.normalize(hist1, hist1).flatten()
                hist2 = cv2.normalize(hist2, hist2).flatten()
                similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
                
                if similarity > similarity_threshold:
                    save_frame = False
                    skipped_similar += 1
            
            if save_frame:
                filename = f"frame_{collected:05d}.jpg"
                filepath = os.path.join(output_dir, filename)
                cv2.imwrite(filepath, frame)
                prev_frame = frame.copy()
                collected += 1
                
                if collected % 50 == 0:
                    progress = (collected / num_frames) * 100
                    print(f"Progress: {collected}/{num_frames} ({progress:.1f}%) - Skipped similar: {skipped_similar}")
    
    cap.release()
    
    print(f"\n{'='*60}")
    print(f"Collection completed!")
    print(f"  Collected: {collected} frames")
    print(f"  Processed: {frame_count} frames")
    print(f"  Skipped similar: {skipped_similar}")
    print(f"  Saved to: {output_dir}")
    print(f"{'='*60}")


def collect_from_multiple_sources(sources, output_dir='raw_frames', 
                                  frames_per_source=200):
    """
    Collect frames dari multiple sources sekaligus
    
    Args:
        sources: List of video sources (CCTV URLs, YouTube URLs, local paths)
        output_dir: Base output directory
        frames_per_source: Jumlah frame per source
    """
    for idx, source in enumerate(sources):
        print(f"\n{'='*60}")
        print(f"Processing source {idx+1}/{len(sources)}")
        print(f"Source: {source}")
        print(f"{'='*60}")
        
        # Create subdirectory for each source
        source_name = f"source_{idx+1}"
        source_dir = os.path.join(output_dir, source_name)
        
        collect_frames_from_source(
            source=source,
            output_dir=source_dir,
            num_frames=frames_per_source,
            interval=30,
            skip_similar=True
        )
    
    print(f"\n{'='*60}")
    print(f"All sources processed!")
    print(f"Total sources: {len(sources)}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")