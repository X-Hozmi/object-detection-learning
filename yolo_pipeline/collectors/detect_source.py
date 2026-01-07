import os

def detect_source_type(source):
    """
    Deteksi tipe source video
    
    Returns:
        'youtube', 'cctv', 'local', or 'unknown'
    """
    source_lower = source.lower()
    
    if 'youtube.com' in source_lower or 'youtu.be' in source_lower:
        return 'youtube'
    elif source_lower.startswith(('http://', 'https://', 'rtsp://', 'rtmp://')):
        return 'cctv'
    elif os.path.exists(source):
        return 'local'
    else:
        return 'unknown'