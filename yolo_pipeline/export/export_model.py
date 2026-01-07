from ultralytics import YOLO

def export_model(model_path, format='onnx'):
    """
    Export model ke format lain untuk deployment
    
    Formats: onnx, torchscript, tflite, etc.
    """
    model = YOLO(model_path)
    model.export(format=format)
    print(f"Model exported to {format} format")