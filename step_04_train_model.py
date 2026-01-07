from yolo_pipeline.training.train import train_yolo_model

if __name__ == "__main__":
    print("\n=== STEP 4: TRAIN MODEL ===")
    print("Sangat disarankan untuk menggunakan GPU untuk training model YOLO.")
    print("Selain menggunakan GPU lokal, bisa gunakan Google Colab gratis dengan GPU.")
    print("Apabila ingin menggunakan Google Colab, silakan upload Model_Training.ipynb yang sudah disediakan")
    print("Serta dataset yang sudah dibuat pada langkah 03 ke Google Drive Anda")
    print("Lalu ubah path pada dataset.yaml menjadi /content/drive/MyDrive/dataset/folder_dataset_anda")
    print("Serta pastikan untuk mengubah jenis runtime pada Runtime > Change runtime type > Hardware accelerator menjadi GPU\n")
    
    results = train_yolo_model(
        dataset_yaml='dataset/binatang/dataset.yaml',
        epochs=100,
        img_size=640,
        batch_size=8,
        model_version='v8',
        model_size='n',
        model_name='binatang',
        device='0',
        dataset_type='mixed'
    )