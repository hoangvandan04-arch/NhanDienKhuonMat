import cv2
import os
import csv
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox


def extract_frames_and_label(video_path, label, output_dir, every_n_frames=5):
    """
    Trích xuất frame từ video và gán cùng một class label cho toàn bộ frame.

    Ví dụ:
        Video: NguyenVanA.mp4
        Label: NguyenVanA

    Kết quả:
        dataset/
            NguyenVanA/
                frame_000001.jpg
                frame_000002.jpg
                ...
            labels.csv
    """

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Không thể mở video.")

    # Thông tin video
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    label = label.strip()

    if not label:
        raise ValueError("Nhãn không được để trống.")

    # Tạo thư mục dữ liệu
    label_dir = os.path.join(output_dir, label)
    os.makedirs(label_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, "labels.csv")

    file_exists = os.path.exists(csv_path)

    csv_file = open(csv_path, "a", newline="", encoding="utf-8-sig")
    writer = csv.writer(csv_file)

    if not file_exists:
        writer.writerow([
            "image",
            "label",
            "frame_index",
            "timestamp_seconds"
        ])

    frame_index = 0
    saved_count = 0


    frame_index = 0
    saved_count = 0

    print("=" * 60)
    print("TRÍCH XUẤT FRAME VÀ GÁN NHÃN")
    print("=" * 60)
    print(f"Video       : {video_path}")
    print(f"FPS         : {fps:.2f}")
    print(f"Tổng frame  : {total_frames}")
    print(f"Thời lượng  : {duration:.2f} giây")
    print(f"Nhãn        : {label}")
    print(f"Mỗi         : {every_n_frames} frame lấy 1 frame")
    print("=" * 60)

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        if frame_index % every_n_frames == 0:

            filename = f"frame_{saved_count + 1:06d}.jpg"
            image_path = os.path.join(label_dir, filename)

            cv2.imwrite(image_path, frame)

            timestamp = frame_index / fps if fps > 0 else 0

            writer.writerow([
                os.path.join(label, filename),
                label,
                frame_index,
                round(timestamp, 3)
            ])

            saved_count += 1

            print(
                f"[{saved_count:05d}] "
                f"frame={frame_index:06d} "
                f"time={timestamp:.2f}s "
                f"label={label}"
            )

        frame_index += 1

    cap.release()
    csv_file.close()

    print("\nHoàn tất!")
    print(f"Số frame đã trích xuất: {saved_count}")
    print(f"Thư mục dữ liệu       : {label_dir}")
    print(f"File nhãn              : {csv_path}")

    return saved_count


def main():

    root = tk.Tk()
    root.withdraw()

    # Chọn video
    video_path = filedialog.askopenfilename(
        title="Chọn video khuôn mặt",
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mov *.mkv"),
            ("All files", "*.*")
        ]
    )

    if not video_path:
        return

    # Nhập nhãn
    label = simpledialog.askstring(
        "Gán nhãn",
        "Nhập nhãn cho video:\n\n"
        "Ví dụ: NguyenVanA, Person01, Student01..."
    )

    if not label:
        messagebox.showwarning(
            "Thiếu nhãn",
            "Bạn chưa nhập nhãn."
        )
        return

    # Chọn thư mục lưu dataset
    output_dir = filedialog.askdirectory(
        title="Chọn thư mục lưu dataset"
    )

    if not output_dir:
        return

    # Nhập số frame
    every_n_frames = simpledialog.askinteger(
        "Tần suất lấy frame",
        "Cứ bao nhiêu frame thì lấy 1 frame?\n\n"
        "Ví dụ:\n"
        "1  = lấy tất cả frame\n"
        "5  = mỗi 5 frame lấy 1 frame\n"
        "10 = mỗi 10 frame lấy 1 frame",
        initialvalue=5,
        minvalue=1
    )

    if every_n_frames is None:
        return

    try:
        count = extract_frames_and_label(
            video_path=video_path,
            label=label,
            output_dir=output_dir,
            every_n_frames=every_n_frames
        )

        messagebox.showinfo(
            "Hoàn tất",
            f"Đã trích xuất {count} frame.\n\n"
            f"Nhãn: {label}\n\n"
            f"Dữ liệu đã được lưu tại:\n"
            f"{output_dir}"
        )

    except Exception as e:
        messagebox.showerror(
            "Lỗi",
            str(e)
        )


if __name__ == "__main__":
    main()
