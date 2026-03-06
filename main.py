import numpy as np
import torch
import pickle
import pandas as pd
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, Request, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from torchvision import transforms
import torch.nn as nn
import io
import json
from pathlib import Path

app = FastAPI(title="AgroSense AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"

# -----------------------
# Load saved objects
# -----------------------

with open("soil_classes.pkl","rb") as f:
    soil_classes = pickle.load(f)

with open("feature_columns.json", "r", encoding="utf-8") as f:
    fertilizer_feature_columns = json.load(f)

with open("fertilizer_xgb_model.pkl", "rb") as f:
    fertilizer_model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    fertilizer_scaler = pickle.load(f)

with open("target_label_encoder.pkl", "rb") as f:
    fertilizer_target_label_encoder = pickle.load(f)

# -----------------------
# Image transform
# -----------------------

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])

# -----------------------
# Soil Model
# -----------------------

class CustomCNN(nn.Module):

    def __init__(self,num_classes):
        super(CustomCNN,self).__init__()

        self.conv1 = nn.Conv2d(3,16,3,padding=1)
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16,32,3,padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(32,64,3,padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2,2)

        self.fc1 = nn.Linear(64*28*28,256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256,num_classes)

    def forward(self,x):

        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))

        x = x.view(x.size(0),-1)

        x = torch.relu(self.fc1(x))
        x = self.dropout(x)

        x = self.fc2(x)

        return x


soil_model = CustomCNN(len(soil_classes))
soil_model.load_state_dict(torch.load("custom_cnn_model.pth",map_location=device))
soil_model.to(device)
soil_model.eval()


# -----------------------
# Soil Prediction
# -----------------------

def predict_soil_type(image_bytes):

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        output = soil_model(tensor)

        _,pred = torch.max(output,1)

    label = pred.item()

    return label,soil_classes[label]


# -----------------------
# Rule Based Crop Recommendation
# -----------------------

def recommend_crop(values,soil_label):

    N,P,K,temp,hum,pH,rain = values

    if pH < 4 or pH > 7.5:
        return ["Not suitable for crop"]

    if N < 50 or P < 20 or K < 20:
        return ["Nutrient Deficient"]

    soil = soil_classes[soil_label]

    crops = []

    if soil == "Alluvial soil":
        crops=["Rice"]
        if N>100: crops.append("Sugarcane")

    elif soil == "Black Soil":
        crops=["Maize"]
        if N>100: crops.append("Cotton")

    elif soil == "Clay soil":
        crops=["Wheat"]
        if N>100: crops.append("Barley")

    elif soil == "Red soil":
        crops=["Vegetables"]
        if N>100: crops.append("Pulses")

    return crops


# -----------------------
# Fertilizer Recommendation (XGBoost)
# -----------------------

FERTILIZER_SOIL_CODE_MAP = {
    "black": 0,
    "clayey": 1,
    "loamy": 2,
    "red": 3,
    "sandy": 4
}

FERTILIZER_CROP_CODE_MAP = {
    "barley": 0,
    "cotton": 1,
    "ground nuts": 2,
    "maize": 3,
    "millets": 4,
    "oil seeds": 5,
    "paddy": 6,
    "pulses": 7,
    "sugarcane": 8,
    "tobacco": 9,
    "wheat": 10
}

SOIL_TO_FERTILIZER_SOIL = {
    "alluvial soil": "loamy",
    "alluvial": "loamy",
    "black soil": "black",
    "black": "black",
    "clay soil": "clayey",
    "clayey": "clayey",
    "clay": "clayey",
    "red soil": "red",
    "red": "red",
    "sandy": "sandy",
    "loamy": "loamy"
}

CROP_TO_FERTILIZER_CROP = {
    "rice": "paddy",
    "paddy": "paddy",
    "sugarcane": "sugarcane",
    "maize": "maize",
    "cotton": "cotton",
    "wheat": "wheat",
    "barley": "barley",
    "pulses": "pulses",
    "vegetables": "millets",
    "ground nuts": "ground nuts",
    "groundnuts": "ground nuts",
    "millets": "millets",
    "oil seeds": "oil seeds",
    "oilseeds": "oil seeds",
    "tobacco": "tobacco"
}


def normalize_soil_for_fertilizer(soil_name):

    key = str(soil_name).strip().lower()
    normalized = SOIL_TO_FERTILIZER_SOIL.get(key, "loamy")
    return FERTILIZER_SOIL_CODE_MAP[normalized]


def normalize_crop_for_fertilizer(crops):

    for crop in crops:
        crop_key = str(crop).strip().lower()
        if crop_key in CROP_TO_FERTILIZER_CROP:
            normalized = CROP_TO_FERTILIZER_CROP[crop_key]
            return FERTILIZER_CROP_CODE_MAP[normalized]

    return FERTILIZER_CROP_CODE_MAP["paddy"]


def recommend_fertilizers(values,soil_name,crops,top_n=3):

    N,P,K,temp,hum,pH,rain,moisture = values

    soil_code = normalize_soil_for_fertilizer(soil_name)
    crop_code = normalize_crop_for_fertilizer(crops)

    numeric_columns = ["Temparature", "Humidity", "Moisture", "Nitrogen", "Potassium", "Phosphorous"]
    numeric_values = pd.DataFrame([[temp, hum, moisture, N, K, P]], columns=numeric_columns)
    scaled = fertilizer_scaler.transform(numeric_values)[0]

    features = {
        "Temparature": scaled[0],
        "Humidity": scaled[1],
        "Moisture": scaled[2],
        "Soil Type": soil_code,
        "Crop Type": crop_code,
        "Nitrogen": scaled[3],
        "Potassium": scaled[4],
        "Phosphorous": scaled[5],
        "temp_humidity_interaction": scaled[0] * scaled[1],
        "nitrogen_phosphorous_interaction": scaled[3] * scaled[5]
    }

    model_input = pd.DataFrame([[features[col] for col in fertilizer_feature_columns]], columns=fertilizer_feature_columns)
    probabilities = fertilizer_model.predict_proba(model_input)[0]

    top_indices = np.argsort(probabilities)[::-1][:top_n]
    fertilizer_labels = fertilizer_target_label_encoder.inverse_transform(top_indices)

    return [str(label) for label in fertilizer_labels]


# -----------------------
# Frontend Page
# -----------------------

def render_html_page(filename):

    with open(ROOT_DIR / filename, encoding="utf-8") as f:
        return f.read()


@app.get("/", response_class=HTMLResponse)
def home():

    frontend_index = FRONTEND_DIR / "index.html"
    if frontend_index.exists():
        return FileResponse(frontend_index)
    return render_html_page("index.html")


@app.get("/app.js")
def frontend_app_js():

    return FileResponse(FRONTEND_DIR / "app.js")


@app.get("/style.css")
def frontend_style_css():

    return FileResponse(FRONTEND_DIR / "style.css")


@app.get("/config.js")
def frontend_config_js():

    config_path = FRONTEND_DIR / "config.js"
    if config_path.exists():
        return FileResponse(config_path)
    return Response(
        content="window.AGROSENSE_API_BASE = window.location.origin;",
        media_type="application/javascript"
    )


if (FRONTEND_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")


@app.get("/soil-info", response_class=HTMLResponse)
def soil_info():

    return render_html_page("soil-info.html")


@app.get("/crop-info", response_class=HTMLResponse)
def crop_info():

    return render_html_page("crop-info.html")


@app.get("/fertilizer-info", response_class=HTMLResponse)
def fertilizer_info():

    return render_html_page("fertilizer-info.html")


# -----------------------
# Prediction API
# -----------------------

@app.post("/predict")

async def predict(
    request: Request,
    image: UploadFile = File(None),
    N: float = Form(None),
    P: float = Form(None),
    K: float = Form(None),
    temperature: float = Form(None),
    humidity: float = Form(None),
    moisture: float = Form(None),
    pH: float = Form(None),
    rainfall: float = Form(None)
):

    content_type = request.headers.get("content-type", "").lower()

    if "application/json" in content_type:
        payload = await request.json()

        def parse_number(key):
            try:
                return float(payload[key])
            except KeyError as exc:
                raise HTTPException(status_code=422, detail=f"Missing field: {key}") from exc
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=f"Invalid number for field: {key}") from exc

        temperature_val = parse_number("temperature")
        humidity_val = parse_number("humidity")
        moisture_val = parse_number("moisture")
        n_val = parse_number("nitrogen")
        p_val = parse_number("phosphorous")
        k_val = parse_number("potassium")

        soil_name = str(payload.get("soil_type", "loamy")).strip()
        crop_name = str(payload.get("crop_type", "paddy")).strip()

        values = [n_val, p_val, k_val, temperature_val, humidity_val, 6.5, 100.0, moisture_val]
        fertilizers = recommend_fertilizers(values, soil_name, [crop_name])

        return {
            "predictions": fertilizers,
            "recommended_fertilizers": fertilizers,
            "soil_type": soil_name,
            "selected_crop": crop_name
        }

    required_values = [image, N, P, K, temperature, humidity, moisture, pH, rainfall]
    if any(value is None for value in required_values):
        raise HTTPException(
            status_code=422,
            detail="For non-JSON requests, required fields are image, N, P, K, temperature, humidity, moisture, pH, rainfall."
        )

    image_bytes = await image.read()
    soil_label, soil_name = predict_soil_type(image_bytes)
    values = [N, P, K, temperature, humidity, pH, rainfall, moisture]

    crops = recommend_crop(values[:7], soil_label)
    fertilizers = recommend_fertilizers(values, soil_name, crops)

    return {
        "predictions": fertilizers,
        "soil_type": soil_name,
        "recommended_crops": crops,
        "recommended_fertilizers": fertilizers
    }
