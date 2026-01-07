from yolo_pipeline.training.evaluate import evaluate_model

if __name__ == "__main__":
    print("\n=== STEP 5: EVALUATE ===")

    evaluate_model(
        model_path='runs/detect/train/weights/best.pt',
        dataset_yaml='dataset/binatang/dataset.yaml'
    )