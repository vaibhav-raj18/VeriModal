
from pathlib import Path

import cv2
import numpy as np
import torch
import timm

from PIL import Image
from torchvision import transforms

from config import BASE_DIR


# CHANGE THIS to the exact face crop you selected.
CROP_PATH = (
    BASE_DIR
    / "processed"
    / "d6418e73e74f445eb4c4c76c17924eb0"
    / "face_detection"
    / "face_crops"
    / "crop_frame_003_face_01.jpg"
)

MODEL_PATH = BASE_DIR / "models" / "xception_model.pt"

IMAGE_SIZE = 224

torch.set_num_threads(2)


# Load the exact same Xception checkpoint.
model = timm.create_model(
    "legacy_xception",
    pretrained=False,
    num_classes=2
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state"], strict=True)
model.eval()


# ------------------------------------------------
# PIPELINE A: Standalone inference preprocessing
# ------------------------------------------------

standalone_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

pil_image = Image.open(CROP_PATH).convert("RGB")
standalone_tensor = standalone_transform(pil_image).unsqueeze(0)


# ------------------------------------------------
# PIPELINE B: Flask preprocessing
# ------------------------------------------------

opencv_image = cv2.imread(str(CROP_PATH))

if opencv_image is None:
    raise ValueError("Could not read the selected face crop.")

opencv_rgb = cv2.cvtColor(
    opencv_image,
    cv2.COLOR_BGR2RGB
)

resized = cv2.resize(
    opencv_rgb,
    (IMAGE_SIZE, IMAGE_SIZE),
    interpolation=cv2.INTER_AREA
)

flask_image = resized.astype(np.float32) / 255.0
flask_image = np.transpose(flask_image, (2, 0, 1))

flask_tensor = torch.from_numpy(flask_image)

mean = torch.tensor(
    [0.485, 0.456, 0.406],
    dtype=torch.float32
).view(3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225],
    dtype=torch.float32
).view(3, 1, 1)

flask_tensor = ((flask_tensor - mean) / std).unsqueeze(0)


# ------------------------------------------------
# COMPARE PREPROCESSED TENSORS
# ------------------------------------------------

difference = torch.abs(
    standalone_tensor - flask_tensor
)

print("\n========== PREPROCESSING COMPARISON ==========")

print("Crop:", CROP_PATH.name)
print("Standalone tensor shape:", tuple(standalone_tensor.shape))
print("Flask tensor shape:", tuple(flask_tensor.shape))

print("Mean absolute tensor difference:",
      difference.mean().item())

print("Maximum tensor difference:",
      difference.max().item())


# ------------------------------------------------
# RUN BOTH THROUGH THE SAME MODEL
# ------------------------------------------------

with torch.inference_mode():

    standalone_output = model(standalone_tensor)
    standalone_probs = torch.softmax(
        standalone_output, dim=1
    )[0]

    flask_output = model(flask_tensor)
    flask_probs = torch.softmax(
        flask_output, dim=1
    )[0]


print("\n========== MODEL PREDICTION COMPARISON ==========")

print("\nSTANDALONE:")
print(f"REAL: {standalone_probs[0].item() * 100:.4f}%")
print(f"FAKE: {standalone_probs[1].item() * 100:.4f}%")

print("\nFLASK:")
print(f"REAL: {flask_probs[0].item() * 100:.4f}%")
print(f"FAKE: {flask_probs[1].item() * 100:.4f}%")

print("\n========== DIFFERENCE ==========")

print(
    "REAL probability difference:",
    abs(
        standalone_probs[0].item()
        - flask_probs[0].item()
    ) * 100,
    "percentage points"
)

print(
    "FAKE probability difference:",
    abs(
        standalone_probs[1].item()
        - flask_probs[1].item()
    ) * 100,
    "percentage points"
)

print("\nComparison completed.")
