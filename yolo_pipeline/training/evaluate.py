from ultralytics import YOLO

def evaluate_model(model_path, dataset_yaml):
    """
    Evaluate trained model
    """
    model = YOLO(model_path)
    
    # Validate
    results = model.val(data=dataset_yaml)
    
    print("\nValidation Results:")
    print(f"mAP50: {results.box.map50:.4f}")
    print(f"mAP50-95: {results.box.map:.4f}")
    
    return results