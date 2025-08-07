import torch
from torchvision import transforms, models
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Model
model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("xray_model.pth", map_location=device))
model = model.to(device)
model.eval()

# Class labels
classes = ["Normal", "Pneumonia", "COVID-19"]

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Predict function
def predict(image_path):
    image = Image.open(image_path)
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
        print(f"Prediction: {classes[predicted.item()]}")

# Example
predict("data/valid/NORMAL/person1946_bacteria_4874.jpeg")
# You can replace the image path with any valid image path to test the prediction.