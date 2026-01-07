import os

def create_dataset_structure(base_dir='dataset'):
    """
    Buat struktur folder dataset YOLO format
    
    Structure:
    dataset/
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
    """
    dirs = [
        f'{base_dir}/images/train',
        f'{base_dir}/images/val',
        f'{base_dir}/labels/train',
        f'{base_dir}/labels/val'
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    print(f"Dataset structure created at {base_dir}/")