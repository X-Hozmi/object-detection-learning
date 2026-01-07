from yolo_pipeline.dataset.structure import create_dataset_structure
from yolo_pipeline.dataset.yaml_creator import create_dataset_yaml

if __name__ == "__main__":
    print("\n=== STEP 3: PREPARE DATASET ===")

    # Buat struktur folder
    # create_dataset_structure('dataset/binatang')

    # Define classes sesuai dengan class yang dibuat pada tahap annotate
    classes = ['bus', 'car', 'jeep', 'motorbike', 'pickup', 'truck', 'van']

    # Buat dataset.yaml
    dataset_yaml = create_dataset_yaml('dataset/kendaraan-indonesia', classes=classes)

    print("\nSetelah annotate, pindahkan files:")
    print("  Images -> dataset/images/train/ (80%) dan dataset/images/val/ (20%)")
    print("  Labels -> dataset/labels/train/ (80%) dan dataset/labels/val/ (20%)")