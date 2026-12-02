import shutil
import random
from pathlib import Path


# ============================================================
# CẤU HÌNH PROJECT
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

# Dataset hiện tại
SOURCE_IMAGES = PROJECT_DIR / "images" / "train"
SOURCE_LABELS = PROJECT_DIR / "labels" / "train"

# Dataset sau khi chia
IMAGES_TRAIN = PROJECT_DIR / "images" / "train_split"
IMAGES_VAL = PROJECT_DIR / "images" / "val"

LABELS_TRAIN = PROJECT_DIR / "labels" / "train_split"
LABELS_VAL = PROJECT_DIR / "labels" / "val"

TRAIN_RATIO = 0.80
RANDOM_SEED = 42


# ============================================================
# 4 NGƯỜI
# ============================================================

PERSONS = [
    "ChauThuyDung",
    "HoangVanDan",
    "MaBaNam",
    "MaThiHien"
]


# ============================================================
# XÓA DATASET SPLIT CŨ
# ============================================================

for folder in [
    IMAGES_TRAIN,
    IMAGES_VAL,
    LABELS_TRAIN,
    LABELS_VAL
]:

    if folder.exists():

        shutil.rmtree(folder)


# ============================================================
# TẠO THƯ MỤC
# ============================================================

IMAGES_TRAIN.mkdir(
    parents=True,
    exist_ok=True
)

IMAGES_VAL.mkdir(
    parents=True,
    exist_ok=True
)

LABELS_TRAIN.mkdir(
    parents=True,
    exist_ok=True
)

LABELS_VAL.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LẤY ẢNH TỪ 4 THƯ MỤC
# ============================================================

image_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
}

image_files = []


for person in PERSONS:

    person_dir = SOURCE_IMAGES / person

    if not person_dir.exists():

        print(
            f"[ERROR] Không tìm thấy thư mục: "
            f"{person_dir}"
        )

        raise SystemExit

    files = [
        p
        for p in person_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in image_extensions
    ]

    print(
        f"{person}: {len(files)} ảnh"
    )

    image_files.extend(files)


# ============================================================
# KIỂM TRA
# ============================================================

if not image_files:

    print(
        "\n[ERROR] Không tìm thấy ảnh."
    )

    raise SystemExit


print("\n" + "=" * 60)

print(
    f"TỔNG ẢNH: {len(image_files)}"
)

print("=" * 60)


# ============================================================
# SHUFFLE
# ============================================================

random.seed(RANDOM_SEED)

random.shuffle(
    image_files
)


# ============================================================
# CHIA TRAIN / VAL
# ============================================================

train_count = int(
    len(image_files) * TRAIN_RATIO
)

train_files = image_files[
    :train_count
]

val_files = image_files[
    train_count:
]


print(
    f"Train: {len(train_files)}"
)

print(
    f"Val  : {len(val_files)}"
)


# ============================================================
# COPY DATASET
# ============================================================

def copy_dataset(
    files,
    image_target,
    label_target
):

    for image_path in files:

        # Lấy tên người
        person = image_path.parent.name

        # Tên ảnh
        filename = image_path.name

        # Đường dẫn label
        label_path = (
            SOURCE_LABELS
            / person
            / image_path.with_suffix(".txt").name
        )

        # Đường dẫn đích
        image_destination = (
            image_target
            / person
            / filename
        )

        label_destination = (
            label_target
            / person
            / label_path.name
        )

        # Tạo thư mục
        image_destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        label_destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Copy ảnh
        shutil.copy2(
            image_path,
            image_destination
        )

        # Copy label
        if label_path.exists():

            shutil.copy2(
                label_path,
                label_destination
            )

        else:

            print(
                f"[WARNING] Thiếu label: "
                f"{label_path}"
            )


# ============================================================
# COPY TRAIN
# ============================================================

print("\nĐang tạo TRAIN...")

copy_dataset(
    train_files,
    IMAGES_TRAIN,
    LABELS_TRAIN
)


# ============================================================
# COPY VAL
# ============================================================

print("Đang tạo VALIDATION...")

copy_dataset(
    val_files,
    IMAGES_VAL,
    LABELS_VAL
)


# ============================================================
# HOÀN TẤT
# ============================================================

print("\n" + "=" * 60)

print("CHIA DATASET HOÀN TẤT")

print("=" * 60)

print(
    f"Tổng ảnh : {len(image_files)}"
)

print(
    f"Train    : {len(train_files)}"
)

print(
    f"Val      : {len(val_files)}"
)

print(
    f"\nTrain images:"
)

print(
    IMAGES_TRAIN
)

print(
    f"\nVal images:"
)

print(
    IMAGES_VAL
)

print("=" * 60)