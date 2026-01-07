from yolo_pipeline.collectors.frame_collector import collect_frames_from_source, collect_from_multiple_sources

if __name__ == "__main__":
    print("\n=== STEP 1: COLLECTING FRAMES ===")

    # ===== OPTION A: Single Source =====
    # Pilih salah satu source:
    
    # CCTV Stream
    # Untuk CCTV, bisa bersumber dari mana saja, namun pastikan format yang di dapat adalah m3u8.
    # Ini bisa dicari dengan cara mengunjungi halaman CCTV, lalu inspect element pada browser,
    # dan cari link m3u8 pada network activity.
    # source = "https://eofficev2.bekasikota.go.id/backupcctv/m3/Samping_RS_Primaya_Bekasi.m3u8"
    
    # YouTube Video (butuh: pip install yt-dlp)
    # source = "https://www.youtube.com/watch?v=_oaFDtkK8xw"
    
    # Local Video File
    # source = "videos/sample_video_1.mp4"
    
    # Uncomment untuk collect dari single source
    # collect_frames_from_source(
    #     source=source,
    #     output_dir='raw_frames',
    #     num_frames=500,
    #     interval=30,
    #     skip_similar=True  # Set True untuk CCTV statis, False untuk video dinamis
    # )
    
    # ===== OPTION B: Multiple Sources (RECOMMENDED) =====
    # Collect dari multiple sources untuk dataset yang lebih diverse
    
    sources = [
        # CCTV Streams
        # "https://eofficev2.bekasikota.go.id/backupcctv/m3/Samping_RS_Primaya_Bekasi.m3u8",
        
        # YouTube Videos
        # "https://www.youtube.com/watch?v=_oaFDtkK8xw",
        
        # Local Videos
        # "videos/sample_video_1.mp4",
    ]
    
    # Uncomment untuk collect dari multiple sources
    # collect_from_multiple_sources(
    #     sources=sources,
    #     output_dir='raw_frames',
    #     frames_per_source=200  # 200 frames per source
    # )