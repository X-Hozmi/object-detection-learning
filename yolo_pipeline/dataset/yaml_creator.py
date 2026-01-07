import yaml
from pathlib import Path

def create_dataset_yaml(base_dir='dataset', classes=['vehicle', 'person', 'motorcycle']):
    """
    Buat file dataset.yaml untuk training
    
    Args:
        base_dir: Base directory dataset
        classes: List nama class yang ingin dideteksi
    """
    yaml_content = {
        'path': str(Path(base_dir).absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(classes),
        'names': classes
    }
    
    yaml_path = f'{base_dir}/dataset.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    
    print(f"Dataset YAML created: {yaml_path}")
    return yaml_path