import torch
import timm
from PIL import Image
from torchvision import transforms
from pathlib import Path

MODEL_PATH = Path("models/xception_model.pt")
IMAGE_PATH = Path(
    "processed/0f46d5f77560464a815bd6a05892e1a6/"
    "face_detection/face_crops/crop_frame_001_face_01.jpg"
)

print("Loading Xception model...")

device = torch.device("cpu")

model = timm.create_model(
    "legacy_xception",
    pretrained=False,
    num_classes=2
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state"], strict=True)
model.eval()

print("Model loaded successfully!")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

print("Loading face crop...")

image = Image.open(IMAGE_PATH).convert("RGB")
input_tensor = transform(image).unsqueeze(0)

print("Running inference...")

with torch.no_grad():
    output = model(input_tensor)
    probabilities = torch.softmax(output, dim=1)[0]

real_score = probabilities[0].item() * 100
fake_score = probabilities[1].item() * 100

prediction = "FAKE" if fake_score > real_score else "REAL"
confidence = max(real_score, fake_score)

print("\n========== VERIMODAL XCEPTION RESULT ==========")
print(f"Prediction: {prediction}")
print(f"REAL probability: {real_score:.2f}%")
print(f"FAKE probability: {fake_score:.2f}%")
print(f"Predicted-class score: {confidence:.2f}%")
print("================================================")
