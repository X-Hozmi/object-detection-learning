from ultralytics import YOLO

def train_yolo_model(dataset_yaml, epochs=100, img_size=640, batch_size=16, 
                     model_version='v8', model_size='n', model_name='train',
                     device='0', dataset_type='cctv'):
    """
    Train YOLOv8 model
    
    Args:
        dataset_yaml: Path ke dataset.yaml
        epochs: Jumlah epoch training
        img_size: Ukuran input image
        batch_size: Batch size (sesuaikan dengan VRAM)
        model_version: v8/v11
        model_size: n/s/m/l/x (nano/small/medium/large/xlarge)
        model_name: Nama model untuk penyimpanan
        device: '0' untuk GPU, 'cpu' untuk CPU
        dataset_type: 'cctv', 'gaming', 'mixed' - menentukan augmentation strategy
    """
    # Load base model
    model = YOLO(f'../../models/pre-trained/yolo{model_version}{model_size}.pt')

    # Augmentation presets berdasarkan dataset type
    aug_presets = {
        'cctv': {
            # CCTV: Kamera tetap, view stabil, kondisi lighting bervariasi
            'degrees': 0.0,        # No rotation (kamera tetap)
            'translate': 0.1,      # Sedikit translate
            'scale': 0.5,          # Moderate scale
            'shear': 0.0,          # No shear
            'perspective': 0.0,    # No perspective (sudut tetap)
            'flipud': 0.0,         # No vertical flip
            'fliplr': 0.5,         # Horizontal flip OK
            'mosaic': 1.0,         # Gunakan mosaic
            'mixup': 0.0,          # No mixup
            'hsv_h': 0.015,        # Moderate hue (siang/malam)
            'hsv_s': 0.7,          # High saturation variance
            'hsv_v': 0.4,          # High value variance (lighting)
        },
        'gaming': {
            # GAMING: Kamera dinamis, rotasi, zoom, efek visual, banyak motion
            'degrees': 15.0,       # ENABLE rotation (kamera FPS bergerak)
            'translate': 0.2,      # High translate (rapid movement)
            'scale': 0.9,          # High scale variance (zoom in/out)
            'shear': 5.0,          # Enable shear (motion blur effect)
            'perspective': 0.0005, # Sedikit perspective (FOV changes)
            'flipud': 0.0,         # No vertical flip (gravitasi konsisten)
            'fliplr': 0.5,         # Horizontal flip OK
            'mosaic': 1.0,         # Mosaic untuk variasi komposisi
            'mixup': 0.15,         # Enable mixup (overlapping objects, chaos)
            'hsv_h': 0.02,         # Moderate hue (map lighting)
            'hsv_s': 0.8,          # High saturation (game visuals)
            'hsv_v': 0.5,          # High value (muzzle flash, explosions)
            'copy_paste': 0.1,     # Copy-paste untuk duplicate object
        },
        'mixed': {
            # MIXED: Balanced untuk dataset campuran
            'degrees': 5.0,
            'translate': 0.15,
            'scale': 0.7,
            'shear': 2.0,
            'perspective': 0.0002,
            'flipud': 0.0,
            'fliplr': 0.5,
            'mosaic': 1.0,
            'mixup': 0.05,
            'hsv_h': 0.018,
            'hsv_s': 0.75,
            'hsv_v': 0.45,
        }
    }
    
    # Select augmentation preset
    aug_params = aug_presets.get(dataset_type, aug_presets['cctv'])

    print(f"\nUsing augmentation preset: {dataset_type.upper()}")
    print("Augmentation parameters:")
    for key, value in aug_params.items():
        print(f"  {key}: {value}")
    
    # Train
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        device=device,
        patience=50,  # Early stopping patience
        save=True,
        project='runs/detect',
        name=model_name,
        exist_ok=True,
        **aug_params
    )
    
    print("\n" + "="*50)
    print("Training completed!")
    print("="*50)
    
    return results