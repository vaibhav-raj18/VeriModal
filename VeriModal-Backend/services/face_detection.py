import cv2
import shutil
import numpy as np
import torch

from PIL import Image
from facenet_pytorch import MTCNN

from config import PROCESSED_FOLDER


# Initialize MTCNN once and reuse it.
_device = torch.device("cpu")

_face_detector = MTCNN(
    image_size=224,
    margin=0,
    min_face_size=40,
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    post_process=False,
    keep_all=True,
    device=_device
)


def detect_faces(video_id):
    """
    Detect faces using MTCNN, save 224x224 face crops,
    and generate annotated video frames.
    """

    frame_folder = PROCESSED_FOLDER / video_id
    output_folder = frame_folder / "face_detection"
    crops_folder = output_folder / "face_crops"

    if not frame_folder.exists():
        raise FileNotFoundError(
            "Processed frames not found. Inspect the video first."
        )

    frame_files = sorted(frame_folder.glob("frame_*.jpg"))

    if not frame_files:
        raise FileNotFoundError("No extracted frames were found.")

    # Remove previous detection results.
    if output_folder.exists():
        shutil.rmtree(output_folder)

    output_folder.mkdir(parents=True, exist_ok=True)
    crops_folder.mkdir(parents=True, exist_ok=True)

    results = []
    total_faces = 0

    for frame_path in frame_files:

        frame = cv2.imread(str(frame_path))

        if frame is None:
            continue

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        boxes, probabilities = _face_detector.detect(pil_image)

        detected_faces = []

        if boxes is not None and probabilities is not None:

            boxes = np.asarray(boxes, dtype=np.float32)
            probabilities = np.asarray(
                probabilities, dtype=np.float32
            ).reshape(-1)

            valid_indices = [
                index
                for index, box in enumerate(boxes)
                if np.isfinite(box).all()
                and box[2] > box[0]
                and box[3] > box[1]
                and np.isfinite(probabilities[index])
                and probabilities[index] >= 0.90
            ]

            if valid_indices:

                selected_boxes = boxes[valid_indices]

                face_tensors = _face_detector.extract(
                    pil_image,
                    selected_boxes,
                    save_path=None
                )

                if face_tensors is not None:

                    if face_tensors.ndim == 3:
                        face_tensors = face_tensors.unsqueeze(0)

                    for face_index, (box, face_tensor) in enumerate(
                        zip(selected_boxes, face_tensors),
                        start=1
                    ):

                        x1, y1, x2, y2 = box

                        x1 = max(0, int(round(x1)))
                        y1 = max(0, int(round(y1)))
                        x2 = min(frame.shape[1], int(round(x2)))
                        y2 = min(frame.shape[0], int(round(y2)))

                        if x2 <= x1 or y2 <= y1:
                            continue

                        # MTCNN returns RGB tensors in the 0-255 range
                        # because post_process=False.
                        face_rgb = (
                            face_tensor
                            .permute(1, 2, 0)
                            .cpu()
                            .numpy()
                        )

                        face_rgb = np.clip(
                            face_rgb, 0, 255
                        ).astype(np.uint8)

                        face_bgr = cv2.cvtColor(
                            face_rgb,
                            cv2.COLOR_RGB2BGR
                        )

                        crop_filename = (
                            f"crop_{frame_path.stem}_face_{face_index:02d}.jpg"
                        )

                        crop_path = crops_folder / crop_filename

                        if not cv2.imwrite(
                            str(crop_path),
                            face_bgr
                        ):
                            raise RuntimeError(
                                f"Unable to save face crop: {crop_filename}"
                            )

                        detected_faces.append({
                            "x": x1,
                            "y": y1,
                            "width": x2 - x1,
                            "height": y2 - y1,
                            "crop_filename": crop_filename,
                            "detection_confidence": float(
                                probabilities[valid_indices[face_index - 1]]
                            )
                        })

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                        total_faces += 1

        output_filename = f"detected_{frame_path.name}"
        output_path = output_folder / output_filename

        if not cv2.imwrite(str(output_path), frame):
            raise RuntimeError(
                f"Unable to save annotated frame: {output_filename}"
            )

        results.append({
            "frame": frame_path.name,
            "face_count": len(detected_faces),
            "faces": detected_faces,
            "annotated_filename": output_filename
        })

    return {
        "video_id": video_id,
        "frames_analyzed": len(results),
        "total_faces_detected": total_faces,
        "annotated_frames_folder": str(output_folder),
        "face_crops_folder": str(crops_folder),
        "results": results
    }
