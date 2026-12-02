from ultralytics import YOLO
from pathlib import Path
import cv2

# =========================================================
# 1. ĐƯỜNG DẪN MODEL ĐÃ TRAIN
# =========================================================

MODEL_PATH = r"runs\detect\face_4_persons\weights\best.pt"

model = YOLO(MODEL_PATH)

print("\n========================================")
print("DANH SÁCH CLASS")
print("========================================")

for class_id, name in model.names.items():
    print(f"{class_id} = {name}")


# =========================================================
# 2. ẢNH TEST CỦA 4 NGƯỜI
# =========================================================

TEST_IMAGES = [
    r"Data\ChauThuyDung\frame_000001.jpg",
    r"Data\HoangVanDan\frame_000001.jpg",
    r"Data\MaBaNam\frame_000001.jpg",
    r"Data\MaThiHien\frame_000001.jpg"
]


# =========================================================
# 3. TEST TỪNG ẢNH
# =========================================================

for image_path in TEST_IMAGES:

    print("\n========================================")
    print(f"ĐANG TEST: {image_path}")
    print("========================================")

    if not Path(image_path).exists():
        print("❌ Không tìm thấy ảnh!")
        continue

    results = model.predict(
        source=image_path,
        conf=0.50,
        verbose=False
    )

    result = results[0]

    print(f"Số khuôn mặt phát hiện: {len(result.boxes)}")

    if len(result.boxes) == 0:
        print("❌ Không phát hiện khuôn mặt")
        continue

    for box in result.boxes:

        class_id = int(box.cls[0])
        conf = float(box.conf[0])

        class_name = model.names[class_id]

        print(
            f"→ Nhận diện: {class_name}"
            f" | Độ tin cậy: {conf:.2f}"
        )


print("\n========================================")
print("HOÀN THÀNH TEST 4 NGƯỜI")
print("========================================")