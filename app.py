import os
import joblib
import requests
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="NABTA AgriTech API (Irrigation & Crop Recommendation)")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
API_KEY = os.getenv("API_KEY", "4bfbf537c3bf4dd1b3e01516263005")

# ==============================================================================
# CONFIGURATIONS
# ==============================================================================
CROP_KC_LOOKUP = {
    "Rice": 1.20, "Banana": 1.20, "Tomato": 1.15, "Potato": 1.15, "Cabbage": 1.05,
    "Maize": 1.20, "Wheat": 1.15, "Cotton": 1.15, "Soybean": 1.15, "Onion": 1.05,
    "Sunflower": 1.10, "Coffee": 1.05, "Mango": 1.10, "Sugarcane": 1.25, "Sorghum": 1.00,
    "Barley": 1.10, "Chickpea": 1.00, "Groundnut": 1.05
}

CROP_MAD_FACTORS = {
    "Rice": 0.40, "Banana": 1.00, "Tomato": 0.95, "Potato": 0.90, "Cabbage": 0.95,
    "Maize": 0.85, "Wheat": 0.80, "Cotton": 0.75, "Soybean": 0.75, "Onion": 1.05,
    "Sunflower": 0.70, "Coffee": 0.85, "Mango": 0.65, "Sugarcane": 0.80, "Sorghum": 0.60,
    "Barley": 0.75, "Chickpea": 0.55, "Groundnut": 0.70
}

# ==============================================================================
# LOAD MODELS
# ==============================================================================
try:
    clf_model  = joblib.load(os.path.join(BASE_DIR, "decision_model.pkl"))
    reg_model  = joblib.load(os.path.join(BASE_DIR, "water_req_model.pkl"))
    crop_model = joblib.load(os.path.join(BASE_DIR, "crop_rec_model.pkl"))
    encoders   = joblib.load(os.path.join(BASE_DIR, "encoders.pkl"))
    feat_info  = joblib.load(os.path.join(BASE_DIR, "feature_lists.pkl"))

    CROP_LIST = sorted(list(encoders['crop_type'].classes_))
    SOIL_LIST = sorted(list(encoders['Soil_Type'].classes_))
    SOIL_FC   = feat_info['soil_fc']
    SOIL_WP   = feat_info['soil_wp']
    
    SOIL_MOISTURE_RANGES = {
        soil: {
            "min": round(max(0.0, SOIL_WP[soil] - 0.02), 2),
            "max": round(SOIL_FC[soil] + 0.04, 2),
        }
        for soil in SOIL_LIST
    }
    print("✅ All AgriTech V3.1 Models Loaded Successfully!")
except Exception as e:
    print(f"❌ Error loading ML Models: {e}")
    CROP_LIST, SOIL_LIST, SOIL_MOISTURE_RANGES = [], [], {}

# ==============================================================================
# SCHEMAS (Pydantic)
# ==============================================================================
class CoordsRequest(BaseModel):
    lat: float
    lon: float

class IrrigationRequest(BaseModel):
    city: str
    crop: str
    soil: str
    moisture: float

class RecommendationRequest(BaseModel):
    city: str
    soil: str
    n_val: float = Field(80.0, alias="N")
    p_val: float = Field(45.0, alias="P")
    k_val: float = Field(80.0, alias="K")

# ==============================================================================
# HELPERS
# ==============================================================================
def fetch_weather(lat=None, lon=None, city=None):
    query = f"{lat},{lon}" if lat and lon else city
    if not query: return None
    url = f"https://api.weatherapi.com/v1/current.json?key={API_KEY}&q={query}&aqi=no"
    try:
        res = requests.get(url, timeout=8)
        if res.status_code == 200:
            d = res.json()
            return {
                "temp": d["current"]["temp_c"],
                "hum":  d["current"]["humidity"],
                "wind": d["current"]["wind_kph"],
                "rain": d["current"].get("precip_mm", 0),
                "city": d["location"]["name"] + "، " + d["location"]["country"],
            }
        return None
    except:
        return None

def infer_climate_zone(temp, rain):
    if temp > 30 and rain < 15: return "Arid"
    elif temp > 24 and rain < 35: return "Semi-arid"
    elif temp > 25 and rain >= 70: return "Tropical"
    elif 19 <= temp <= 24 and 25 <= rain <= 50: return "Mediterranean"
    else: return "Temperate"

def calc_depletion(sm, soil, crop_name):
    fc = SOIL_FC.get(soil, 0.28)
    wp = SOIL_WP.get(soil, 0.12)
    dep = float(np.clip((fc - sm) / (fc - wp + 1e-5), 0, 1.5))
    smpfc = float(np.clip(sm / (fc + 1e-5), 0, 1.2))
    crop_factor = CROP_MAD_FACTORS.get(crop_name, 0.75)
    mad_fraction = np.clip(0.45 * crop_factor, 0.15, 0.65)
    mad = wp + mad_fraction * (fc - wp)
    return dep, smpfc, fc, wp, mad

# ==============================================================================
# ROUTES
# ==============================================================================
@app.get("/")
async def root():
    return {"message": "Welcome to NABTA AgriTech API 🌿", "docs_url": "/docs"}

@app.get("/meta-data")
async def get_meta_data():
    return {
        "crops": CROP_LIST,
        "soils": SOIL_LIST,
        "soil_moisture_ranges": SOIL_MOISTURE_RANGES
    }

@app.post("/weather")
async def get_weather(payload: CoordsRequest):
    weather = fetch_weather(lat=payload.lat, lon=payload.lon)
    if weather: return weather
    raise HTTPException(status_code=400, detail="تعذر جلب الطقس الإحداثي الحالي")

@app.post("/predict-irrigation")
async def predict_irrigation(payload: IrrigationRequest):
    if payload.crop not in CROP_LIST or payload.soil not in SOIL_LIST:
        raise HTTPException(status_code=400, detail="نوع المحصول أو التربة غير مدعوم")

    moisture_range = SOIL_MOISTURE_RANGES[payload.soil]
    if not (moisture_range['min'] <= payload.moisture <= moisture_range['max']):
        raise HTTPException(status_code=400, detail=f"الرطوبة لتربة {payload.soil} يجب أن تكون بين {moisture_range['min']*100}% و {moisture_range['max']*100}%")

    w = fetch_weather(city=payload.city)
    if not w: raise HTTPException(status_code=400, detail="فشل سحب الطقس الفعلي")

    zone_name = infer_climate_zone(w['temp'], w['rain'])
    crop_enc = encoders['crop_type'].transform([payload.crop])[0]
    soil_enc = encoders['Soil_Type'].transform([payload.soil])[0]
    zone_enc = encoders['Climate_Zone'].transform([zone_name])[0]

    dep, smpfc, fc, wp, mad = calc_depletion(payload.moisture, payload.soil, payload.crop)

    X1 = np.array([[w['temp'], w['hum'], w['rain'], dep, smpfc, crop_enc, soil_enc, fc, wp]])
    prediction = int(clf_model.predict(X1)[0])
    confidence = round(float(clf_model.predict_proba(X1)[0][prediction]) * 100, 1)

    water_amount = 0.0
    if prediction == 1:
        ra_lookup = {"Tropical": 30, "Arid": 33, "Temperate": 22, "Semi-arid": 29, "Mediterranean": 26}
        eto = round(0.0023 * (w['temp'] + 17.8) * (9**0.5) * 0.408 * ra_lookup.get(zone_name, 28), 2)
        kc_val = CROP_KC_LOOKUP.get(payload.crop, 1.10)
        X2 = np.array([[w['temp'], w['hum'], w['rain'], crop_enc, zone_enc, eto, kc_val, payload.moisture]])
        water_amount = round(float(reg_model.predict(X2)[0]), 1)

    return {
        "weather": w,
        "climate_zone": zone_name,
        "needs_irrigation": prediction == 1,
        "decision": "🚿 ري الآن" if prediction == 1 else "✅ لا يحتاج ري",
        "water_amount_liters_per_m2": water_amount,
        "confidence_percentage": confidence,
        "soil_moisture_percentage": round(payload.moisture * 100, 1),
        "mad_percentage": round(mad * 100, 1)
    }

@app.post("/recommend-crop")
async def recommend_crop(payload: RecommendationRequest):
    if payload.soil not in SOIL_LIST: raise HTTPException(status_code=400, detail="نوع التربة غير مدعوم")
    
    w = fetch_weather(city=payload.city)
    if not w: raise HTTPException(status_code=400, detail="تعذر جلب الطقس")

    soil_enc = encoders['Soil_Type'].transform([payload.soil])[0]
    N_P_ratio = payload.n_val / (payload.p_val + 1)
    N_K_ratio = payload.n_val / (payload.k_val + 1)
    NPK_total = payload.n_val + payload.p_val + payload.k_val

    X3 = np.array([[payload.n_val, payload.p_val, payload.k_val, w['temp'], w['hum'], w['rain'], soil_enc, N_P_ratio, N_K_ratio, NPK_total]])
    
    prob = crop_model.predict_proba(X3)[0]
    top3_idx = np.argsort(prob)[::-1][:3]
    return {
        "city": w['city'],
        "soil_type": payload.soil,
        "top_3_crops": [{"crop": CROP_LIST[i], "confidence": round(float(prob[i]) * 100, 1)} for i in top3_idx]
    }