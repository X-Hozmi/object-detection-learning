def get_youtube_stream_url(youtube_url):
    """
    Ambil direct stream URL dari YouTube menggunakan yt-dlp
    
    Args:
        youtube_url: URL video YouTube
        
    Returns:
        Direct stream URL atau None jika gagal
    """
    try:
        import yt_dlp
        
        ydl_opts = {
            'format': 'best[ext=mp4]',
            'quiet': True,
            'no_warnings': True
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=False)
            stream_url = info['url']
            return stream_url
            
    except ImportError:
        print("yt-dlp not installed. Installing...")
        print("Run: pip install yt-dlp")
        return None
    except Exception as e:
        print(f"Error getting YouTube stream: {e}")
        return None