from ultralytics import YOLO

# Load mô hình YOLOv8 Nano
model = YOLO("yolov8n.pt")

# Huấn luyện
results = model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    device="cpu",
    workers=4,
    project="runs",
    name="face_dr_quy"
)