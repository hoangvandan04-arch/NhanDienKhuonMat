import cv2
from pathlib import Path


# ============================================================
# CẤU HÌNH PROJECT
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

# Thư mục chứa ảnh 4 người
DATA_DIR = PROJECT_DIR / "Data"

# Thư mục lưu label YOLO
LABEL_DIR = PROJECT_DIR / "Label"

# Thư mục lưu ảnh preview có bounding box
PREVIEW_DIR = PROJECT_DIR / "Preview"

# Model YuNet
MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "face_detection_yunet_2023mar.onnx"
)


# ============================================================
# 4 CLASS - 4 NGƯỜI
# ============================================================

CLASS_MAP = {
    "ChauThuyDung": 0,
    "HoangVanDan": 1,
    "MaBaNam": 2,
    "MaThiHien": 3
}


# Tên hiển thị
CLASS_NAMES = {
    0: "ChauThuyDung",
    1: "HoangVanDan",
    2: "MaBaNam",
    3: "MaThiHien"
}


# ============================================================
# CẤU HÌNH YUNET
# ============================================================

CONFIDENCE_THRESHOLD = 0.60
NMS_THRESHOLD = 0.30
INPUT_SIZE = (320, 320)


# ============================================================
# CHUYỂN BOUNDING BOX SANG YOLO
# ============================================================

def convert_to_yolo(
    x,
    y,
    w,
    h,
    image_width,
    image_height
):
    """
    Chuyển bounding box:

        x, y, w, h

    sang YOLO:

        center_x center_y width height

    Tọa độ được normalize về [0, 1].
    """

    center_x = (x + w / 2) / image_width
    center_y = (y + h / 2) / image_height

    norm_w = w / image_width
    norm_h = h / image_height

    return (
        center_x,
        center_y,
        norm_w,
        norm_h
    )


# ============================================================
# XỬ LÝ 1 ẢNH
# ============================================================

def process_image(
    image_path,
    label_path,
    preview_path,
    detector,
    class_id,
    class_name
):
    """
    Đọc ảnh
    → phát hiện khuôn mặt bằng YuNet
    → tạo YOLO label
    → vẽ bounding box
    → lưu preview
    """

    image = cv2.imread(
        str(image_path)
    )

    if image is None:

        print(
            f"[WARNING] Không đọc được ảnh: "
            f"{image_path}"
        )

        return 0


    height, width = image.shape[:2]


    # --------------------------------------------------------
    # YuNet cần kích thước ảnh hiện tại
    # --------------------------------------------------------

    detector.setInputSize(
        (width, height)
    )


    # --------------------------------------------------------
    # Phát hiện khuôn mặt
    # --------------------------------------------------------

    _, faces = detector.detect(
        image
    )


    if faces is None:

        faces = []


    yolo_lines = []

    preview = image.copy()


    # ========================================================
    # DUYỆT CÁC KHUÔN MẶT
    # ========================================================

    for face in faces:

        # YuNet:
        #
        # face[0] = x
        # face[1] = y
        # face[2] = width
        # face[3] = height
        #
        # face[14] = confidence

        x, y, w, h = face[:4]

        confidence = float(
            face[-1]
        )


        # ----------------------------------------------------
        # Lọc confidence
        # ----------------------------------------------------

        if confidence < CONFIDENCE_THRESHOLD:

            continue


        # ----------------------------------------------------
        # Chuyển sang số nguyên
        # ----------------------------------------------------

        x = int(round(x))
        y = int(round(y))
        w = int(round(w))
        h = int(round(h))


        # ----------------------------------------------------
        # Giới hạn bounding box trong ảnh
        # ----------------------------------------------------

        x = max(
            0,
            x
        )

        y = max(
            0,
            y
        )

        w = min(
            w,
            width - x
        )

        h = min(
            h,
            height - y
        )


        if w <= 0 or h <= 0:

            continue


        # ====================================================
        # CHUYỂN SANG YOLO
        # ====================================================

        cx, cy, nw, nh = convert_to_yolo(
            x,
            y,
            w,
            h,
            width,
            height
        )


        # ====================================================
        # GHI CLASS ID
        #
        # 0 = ChauThuyDung
        # 1 = HoangVanDan
        # 2 = MaBaNam
        # 3 = MaThiHien
        # ====================================================

        yolo_line = (
            f"{class_id} "
            f"{cx:.6f} "
            f"{cy:.6f} "
            f"{nw:.6f} "
            f"{nh:.6f}"
        )


        yolo_lines.append(
            yolo_line
        )


        # ====================================================
        # VẼ BOUNDING BOX
        # ====================================================

        cv2.rectangle(
            preview,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )


        # ----------------------------------------------------
        # Hiển thị tên người
        # ----------------------------------------------------

        text = (
            f"{class_name} "
            f"{confidence:.2f}"
        )


        cv2.putText(
            preview,
            text,
            (
                x,
                max(
                    25,
                    y - 10
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )


    # ========================================================
    # TẠO THƯ MỤC LABEL
    # ========================================================

    label_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    # ========================================================
    # GHI FILE TXT
    # ========================================================

    with open(
        label_path,
        "w",
        encoding="utf-8"
    ) as file:

        for line in yolo_lines:

            file.write(
                line + "\n"
            )


    # ========================================================
    # TẠO THƯ MỤC PREVIEW
    # ========================================================

    preview_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    # ========================================================
    # LƯU PREVIEW
    # ========================================================

    cv2.imwrite(
        str(preview_path),
        preview
    )


    return len(
        yolo_lines
    )


# ============================================================
# XỬ LÝ TOÀN BỘ DATASET
# ============================================================

def process_dataset():

    print(
        "=" * 70
    )

    print(
        "      TỰ ĐỘNG TẠO LABEL YOLO CHO 4 NGƯỜI"
    )

    print(
        "=" * 70
    )


    # ========================================================
    # HIỂN THỊ CẤU HÌNH
    # ========================================================

    print(
        f"Project : {PROJECT_DIR}"
    )

    print(
        f"Data    : {DATA_DIR}"
    )

    print(
        f"Label   : {LABEL_DIR}"
    )

    print(
        f"Preview : {PREVIEW_DIR}"
    )

    print(
        f"Model   : {MODEL_PATH}"
    )


    # ========================================================
    # HIỂN THỊ CLASS
    # ========================================================

    print(
        "\nCLASS:"
    )


    for name, class_id in CLASS_MAP.items():

        print(
            f"  {class_id} = {name}"
        )


    # ========================================================
    # KIỂM TRA MODEL
    # ========================================================

    if not MODEL_PATH.exists():

        print(
            "\n[ERROR] Không tìm thấy model YuNet:"
        )

        print(
            MODEL_PATH
        )

        print(
            "\nHãy kiểm tra file:"
        )

        print(
            "face_detection_yunet_2023mar.onnx"
        )

        return


    # ========================================================
    # KIỂM TRA DATA
    # ========================================================

    if not DATA_DIR.exists():

        print(
            "\n[ERROR] Không tồn tại thư mục Data:"
        )

        print(
            DATA_DIR
        )

        return


    # ========================================================
    # KHỞI TẠO YUNET
    # ========================================================

    detector = cv2.FaceDetectorYN.create(

        str(MODEL_PATH),

        "",

        INPUT_SIZE,

        CONFIDENCE_THRESHOLD,

        NMS_THRESHOLD,

        5000,

        cv2.dnn.DNN_BACKEND_OPENCV,

        cv2.dnn.DNN_TARGET_CPU
    )


    # ========================================================
    # TẠO THƯ MỤC
    # ========================================================

    LABEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PREVIEW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # ========================================================
    # ĐỊNH DẠNG ẢNH
    # ========================================================

    image_extensions = {

        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"

    }


    # ========================================================
    # THỐNG KÊ
    # ========================================================

    total_images = 0
    total_faces = 0

    person_image_count = {
        name: 0
        for name in CLASS_MAP
    }

    person_face_count = {
        name: 0
        for name in CLASS_MAP
    }


    # ========================================================
    # DUYỆT 4 NGƯỜI
    # ========================================================

    for person_name, class_id in CLASS_MAP.items():

        person_dir = (
            DATA_DIR
            / person_name
        )


        # ----------------------------------------------------
        # Kiểm tra thư mục
        # ----------------------------------------------------

        if not person_dir.exists():

            print(
                f"\n[WARNING] Không tìm thấy:"
            )

            print(
                person_dir
            )

            continue


        print(
            "\n" + "-" * 70
        )

        print(
            f"ĐANG XỬ LÝ: "
            f"{person_name} "
            f"(CLASS {class_id})"
        )

        print(
            "-" * 70
        )


        # ----------------------------------------------------
        # Lấy ảnh
        # ----------------------------------------------------

        image_files = [

            p

            for p in person_dir.rglob("*")

            if (

                p.is_file()

                and

                p.suffix.lower()
                in image_extensions

            )

        ]


        print(
            f"Số ảnh: {len(image_files)}"
        )


        # ----------------------------------------------------
        # Xử lý từng ảnh
        # ----------------------------------------------------

        for index, image_path in enumerate(
            image_files,
            start=1
        ):


            # ================================================
            # Tên file
            # ================================================

            file_name = image_path.name


            # ================================================
            # LABEL
            # ================================================

            label_path = (

                LABEL_DIR

                / person_name

                / image_path.relative_to(
                    person_dir
                ).with_suffix(
                    ".txt"
                )

            )


            # ================================================
            # PREVIEW
            # ================================================

            preview_path = (

                PREVIEW_DIR

                / person_name

                / image_path.relative_to(
                    person_dir
                )

            )


            # ================================================
            # XỬ LÝ
            # ================================================

            face_count = process_image(

                image_path,

                label_path,

                preview_path,

                detector,

                class_id,

                person_name

            )


            # ================================================
            # THỐNG KÊ
            # ================================================

            total_images += 1

            total_faces += face_count

            person_image_count[
                person_name
            ] += 1

            person_face_count[
                person_name
            ] += face_count


            # ================================================
            # HIỂN THỊ TIẾN ĐỘ
            # ================================================

            print(

                f"[{index:04d}/"
                f"{len(image_files):04d}] "

                f"{file_name} -> "

                f"class={class_id} "

                f"{person_name} -> "

                f"{face_count} face"

            )


    # ========================================================
    # TỔNG KẾT
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "HOÀN TẤT TẠO LABEL 4 NGƯỜI"
    )

    print(
        "=" * 70
    )


    print(
        f"\nTổng số ảnh: "
        f"{total_images}"
    )

    print(
        f"Tổng bounding box: "
        f"{total_faces}"
    )


    # ========================================================
    # THỐNG KÊ TỪNG NGƯỜI
    # ========================================================

    print(
        "\nTHỐNG KÊ:"
    )


    for person_name, class_id in CLASS_MAP.items():

        print(

            f"CLASS {class_id} | "
            f"{person_name} | "
            f"Ảnh: "
            f"{person_image_count[person_name]} | "
            f"Face: "
            f"{person_face_count[person_name]}"

        )


    # ========================================================
    # ĐƯỜNG DẪN
    # ========================================================

    print(
        "\nLABEL:"
    )

    print(
        LABEL_DIR
    )


    print(
        "\nPREVIEW:"
    )

    print(
        PREVIEW_DIR
    )


    # ========================================================
    # THÔNG BÁO
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "ĐÃ TẠO LABEL CHO 4 NGƯỜI:"
    )

    print(
        "0 = ChauThuyDung"
    )

    print(
        "1 = HoangVanDan"
    )

    print(
        "2 = MaBaNam"
    )

    print(
        "3 = MaThiHien"
    )

    print(
        "=" * 70
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    try:

        process_dataset()

    except KeyboardInterrupt:

        print(
            "\n[STOP] Đã dừng chương trình."
        )

    except Exception as e:

        print(
            "\n[ERROR]"
        )

        print(
            type(e).__name__
        )

        print(
            e
        )