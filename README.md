
```text
Machine_Learing
├─ dataset
│  └─ plants
│     ├─ data.yaml
│     ├─ README.dataset.txt
│     ├─ README.roboflow.txt
│     ├─ test
│     │  ├─ images
│     │  └─ labels
│     ├─ train
│     │  ├─ images
│     │  └─ labels
│     └─ valid
│        ├─ images
│        └─ labels
├─ models
│  ├─ pre-trained
│  │  ├─ yolov8l.pt
│  │  ├─ yolov8m.pt
│  │  ├─ yolov8n.pt
│  │  ├─ yolov8s.pt
│  │  └─ yolov8x.pt
│  └─ trained
│     ├─ bf6_model.pt
│     └─ plant_model.pt
├─ Model_Training.ipynb
├─ object_detection
├─ requirement.txt
├─ scripts
│  ├─ cctv_object_detector.py
│  ├─ check_person_attributes.py
│  ├─ detect_objects.py
│  ├─ detect_objects_in_video.py
│  └─ detect_plants.py
├─ step_00_training_tips.txt
├─ step_01_collecting_frames.py
├─ step_02_annotate_data.txt
├─ step_03_prepare_dataset.py
├─ step_04_train_model.py
├─ step_05_evaluate_model.py
└─ yolo_pipeline
   ├─ collectors
   │  ├─ detect_source.py
   │  ├─ frame_collector.py
   │  └─ youtube_utils.py
   ├─ dataset
   │  ├─ structure.py
   │  └─ yaml_creator.py
   ├─ export
   │  └─ export_model.py
   └─ training
      ├─ evaluate.py
      └─ train.py
```
