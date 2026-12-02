import cv2
import streamlit as st
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from pathlib import Path
import av

# =========================================================
# CẤU HÌNH TRANG
# =========================================================
st.set_page_config(
    page_title="Face Recognition - Nhận diện 4 Thành viên",
    page_icon="👤",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(PROJECT_DIR / "runs" / "detect" / "face_4_persons" / "weights" / "best.pt")

# 4 NGƯỜI ĐƯỢC ĐĂNG KÝ
KNOWN_PERSONS = {
    "ChauThuyDung",
    "HoangVanDan",
    "MaBaNam",
    "MaThiHien"
}

DISPLAY_NAMES = {
    "ChauThuyDung": "Châu Thùy Dung",
    "HoangVanDan": "Hoàng Văn Dân",
    "MaBaNam": "Ma Bá Nam",
    "MaThiHien": "Ma Thị Hiện"
}

# =========================================================
# GIAO DIỆN CHÍNH
# =========================================================
st.title("👤 Face Recognition - Hệ Thống Nhận Diện 4 Thành Viên")
st.caption("Nhận diện khuôn mặt thời gian thực qua Webcam sử dụng YOLOv8 (Độ chính xác mAP50: 98.8%)")

with st.sidebar:
    st.markdown("### 👥 4 Thành viên đã đăng ký")
    for m in ["ChauThuyDung", "HoangVanDan", "MaBaNam", "MaThiHien"]:
        st.markdown(f"- 🟢 **{DISPLAY_NAMES[m]}** (`{m}`)")
    
    st.divider()
    st.markdown("### ⚙️ Điều chỉnh ngưỡng nhận diện")
    
    confidence = st.slider(
        "Độ nhạy phát hiện (Confidence)",
        min_value=0.15,
        max_value=0.85,
        value=0.45,
        step=0.05,
        help="Ngưỡng tối thiểu để phát hiện khuôn mặt."
    )

    confirm_threshold = st.slider(
        "Ngưỡng xác nhận thành viên",
        min_value=0.30,
        max_value=0.90,
        value=0.60,
        step=0.05,
        help="Từ ngưỡng này trở lên sẽ xác nhận thành viên (Khung xanh). Dưới ngưỡng này là Người lạ (Khung đỏ)."
    )

# Shared config cho luồng xử lý WebRTC
class StreamConfig:
    conf = confidence
    thresh = confirm_threshold

StreamConfig.conf = confidence
StreamConfig.thresh = confirm_threshold

# =========================================================
# LOAD MODEL
# =========================================================
@st.cache_resource
def load_model():
    model = YOLO(MODEL_PATH)
    print("======================================")
    print("MODEL ĐANG DÙNG:", MODEL_PATH)
    print("DANH SÁCH CLASS:")
    for class_id, class_name in model.names.items():
        print(f"  {class_id} -> {class_name}")
    print("======================================")
    return model

try:
    model = load_model()
except Exception as e:
    st.error(f"Không thể tải mô hình: {e}")
    st.stop()

# =========================================================
# CALLBACK CAMERA
# =========================================================
def video_frame_callback(frame):
    img = frame.to_ndarray(format="bgr24")

    # Dự đoán bằng YOLO
    results = model.predict(
        source=img,
        conf=StreamConfig.conf,
        verbose=False
    )
    result = results[0]
    annotated = img.copy()

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        name = model.names[cls_id]

        # Kiểm tra ngưỡng xác nhận
        if name in KNOWN_PERSONS and class_conf >= StreamConfig.thresh:
            display_name = DISPLAY_NAMES.get(name, name)
            label = f"{display_name} {class_conf:.2f}"
            box_color = (0, 255, 0)  # Xanh lá cây
        else:
            label = f"Nguoi la {class_conf:.2f}"
            box_color = (0, 0, 255)  # Đỏ

        # Vẽ bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 3)

        # Vẽ label text
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
        )
        text_x = x1
        text_y = max(y1 - 10, text_height + 10)

        cv2.rectangle(
            annotated,
            (text_x, text_y - text_height - baseline - 5),
            (text_x + text_width + 5, text_y + 5),
            box_color,
            -1
        )

        cv2.putText(
            annotated,
            label,
            (text_x + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    return av.VideoFrame.from_ndarray(annotated, format="bgr24")

# =========================================================
# WEBRTC STREAMER
# =========================================================
webrtc_streamer(
    key="face-recognition-4-members",
    mode=WebRtcMode.SENDRECV,
    video_frame_callback=video_frame_callback,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

st.info(
    f"🟢 **Khung xanh:** Khuôn mặt khớp 1 trong 4 thành viên (≥ {confirm_threshold:.2f}).\n\n"
    f"🔴 **Khung đỏ:** Người lạ hoặc chưa đạt độ tin cậy (< {confirm_threshold:.2f}). Có thể hạ thanh trượt 'Ngưỡng xác nhận' trên thanh bên nếu ánh sáng yếu."
)
