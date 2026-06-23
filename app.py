from flask import Flask, render_template, request, jsonify
import requests
import joblib
import numpy as np
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────
# الإعدادات
# ─────────────────────────────────────────────
API_KEY = "4bfbf537c3bf4dd1b3e01516263005"  # الـ key الخاص بك

# 1. قاموس معاملات المحاصيل الافتراضية (Kc) المتوافق تماماً مع نسخة التدريب V3.1
CROP_KC_LOOKUP = {
    "Rice": 1.20, "Banana": 1.20, "Tomato": 1.15, "Potato": 1.15, "Cabbage": 1.05,
    "Maize": 1.20, "Wheat": 1.15, "Cotton": 1.15, "Soybean": 1.15, "Onion": 1.05,
    "Sunflower": 1.10, "Coffee": 1.05, "Mango": 1.10, "Sugarcane": 1.25, "Sorghum": 1.00,
    "Barley": 1.10, "Chickpea": 1.00, "Groundnut": 1.05
}

# 2. قاموس معاملات الفاو لتحمل الجفاف (MAD_Factor) لربط عتبة الري بدقة ومنع الـ Overfitting
CROP_MAD_FACTORS = {
    "Rice": 0.40, "Banana": 1.00, "Tomato": 0.95, "Potato": 0.90, "Cabbage": 0.95,
    "Maize": 0.85, "Wheat": 0.80, "Cotton": 0.75, "Soybean": 0.75, "Onion": 1.05,
    "Sunflower": 0.70, "Coffee": 0.85, "Mango": 0.65, "Sugarcane": 0.80, "Sorghum": 0.60,
    "Barley": 0.75, "Chickpea": 0.55, "Groundnut": 0.70
}

# ─────────────────────────────────────────────
# تحميل الموديلات المحدثة
# ─────────────────────────────────────────────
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
    # Match the per-soil limits used by the dataset generator. This prevents
    # extrapolation beyond moisture values seen during model training.
    SOIL_MOISTURE_RANGES = {
        soil: {
            "min": round(max(0.0, SOIL_WP[soil] - 0.02), 2),
            "max": round(SOIL_FC[soil] + 0.04, 2),
        }
        for soil in SOIL_LIST
    }
    print("✅ تم تحميل جميع الموديلات المحدثة V3.1 بنجاح وتوافقها التام مع السيرفر")
except Exception as e:
    print(f"❌ خطأ في تحميل الموديلات والملفات: {e}")

# ─────────────────────────────────────────────
# Helper: جلب الطقس
# ─────────────────────────────────────────────
def fetch_weather(lat=None, lon=None, city=None):
    query = f"{lat},{lon}" if lat and lon else city
    if not query:
        return None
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
        else:
            print(f"Weather API Error {res.status_code}: {res.text}")
            return None
    except Exception as e:
        print(f"Weather fetch error: {e}")
        return None

# ─────────────────────────────────────────────
# Helper: استنتاج المنطقة المناخية بناءً على الطقس الفعلي
# ─────────────────────────────────────────────
def infer_climate_zone(temp, rain):
    if temp > 30 and rain < 15:
        return "Arid"
    elif temp > 24 and rain < 35:
        return "Semi-arid"
    elif temp > 25 and rain >= 70:
        return "Tropical"
    elif 19 <= temp <= 24 and 25 <= rain <= 50:
        return "Mediterranean"
    else:
        return "Temperate"

# ─────────────────────────────────────────────
# Helper: حساب الـ Depletion والـ MAD المتوافق علمياً 100% مع نموذج التدريب
# ─────────────────────────────────────────────
def calc_depletion(sm, soil, crop_name):
    # جلب قيم الـ FC و الـ WP من الملف المحفوظ في التدريب لمنع تضارب المدخلات
    fc = SOIL_FC.get(soil, 0.28)
    wp = SOIL_WP.get(soil, 0.12)
    
    dep = float(np.clip((fc - sm) / (fc - wp + 1e-5), 0, 1.5))
    smpfc = float(np.clip(sm / (fc + 1e-5), 0, 1.2))
    
    # ربط نسبة عتبة الري بقاموس المحاصيل الفعلي ليتوافق مع سكريبت التدريب والتوليد الجديد
    crop_factor = CROP_MAD_FACTORS.get(crop_name, 0.75)
    mad_fraction = np.clip(0.45 * crop_factor, 0.15, 0.65)
    
    mad = wp + mad_fraction * (fc - wp)
    return dep, smpfc, fc, wp, mad

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', crops=CROP_LIST, soils=SOIL_LIST,
                           soil_moisture_ranges=SOIL_MOISTURE_RANGES,
                           selected_crop=None, selected_soil=None)

@app.route('/recommend_page')
def recommend_page():
    return render_template('recommend.html', soils=SOIL_LIST, selected_soil=None)

@app.route('/get_weather_by_coords', methods=['POST'])
def get_weather_by_coords():
    data    = request.json
    weather = fetch_weather(lat=data.get('lat'), lon=data.get('lon'))
    if weather:
        return jsonify(weather)
    return jsonify({"error": "تعذر جلب الطقس"}), 400

# ─────────────────────────────────────────────
# ROUTE: التنبؤ بقرار الري (Classification + Regression)
# ─────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        city = request.form.get('city')
        crop = request.form.get('crop')
        soil = request.form.get('soil')

        if crop not in CROP_LIST or soil not in SOIL_LIST:
            return render_template(
                'index.html', crops=CROP_LIST, soils=SOIL_LIST,
                soil_moisture_ranges=SOIL_MOISTURE_RANGES,
                current_crop=crop, current_soil=soil,
                error="Please select a valid crop and soil type."
            ), 400

        try:
            moisture = float(request.form['moisture'])
        except (KeyError, TypeError, ValueError):
            return render_template(
                'index.html', crops=CROP_LIST, soils=SOIL_LIST,
                soil_moisture_ranges=SOIL_MOISTURE_RANGES,
                current_crop=crop, current_soil=soil,
                error="Please enter a valid soil-moisture value."
            ), 400

        moisture_range = SOIL_MOISTURE_RANGES[soil]
        if not np.isfinite(moisture) or not moisture_range['min'] <= moisture <= moisture_range['max']:
            return render_template(
                'index.html', crops=CROP_LIST, soils=SOIL_LIST,
                soil_moisture_ranges=SOIL_MOISTURE_RANGES,
                current_crop=crop, current_soil=soil,
                moisture_value=moisture if np.isfinite(moisture) else None,
                error=(f"Moisture for {soil} must be between "
                       f"{moisture_range['min'] * 100:.0f}% and "
                       f"{moisture_range['max'] * 100:.0f}%.")
            ), 400

        # جلب الطقس
        weather_data = fetch_weather(city=city)
        if not weather_data:
            return render_template('index.html',
                                   crops=CROP_LIST, soils=SOIL_LIST,
                                   soil_moisture_ranges=SOIL_MOISTURE_RANGES,
                                   current_crop=crop, current_soil=soil,
                                   moisture_value=moisture,
                                   decision="⚠️ خطأ: تعذر جلب بيانات الطقس")

        temp = weather_data['temp']
        hum  = weather_data['hum']
        rain = weather_data['rain']

        # استنتاج الـ Climate Zone ديناميكياً بدلاً من تثبيتها
        zone_name = infer_climate_zone(temp, rain)

        # تحويل البيانات النصية باستخدام الـ Encoders
        crop_enc = encoders['crop_type'].transform([crop])[0]
        soil_enc = encoders['Soil_Type'].transform([soil])[0]
        zone_enc = encoders['Climate_Zone'].transform([zone_name])[0]

        # حساب الـ depletion بناءً على المدخلات والمحصول الحالي بدقة علمية
        dep, smpfc, fc, wp, mad = calc_depletion(moisture, soil, crop)
        
        # 1. التنبؤ بقرار الري (9 Features المحدثة تماماً والمطابقة لمصفوفة التدريب)
        X1 = np.array([[temp, hum, rain, dep, smpfc, crop_enc, soil_enc, fc, wp]])
        prediction = int(clf_model.predict(X1)[0])
        confidence = round(float(clf_model.predict_proba(X1)[0][prediction]) * 100, 1)

        # 2. حساب كمية المياه إن كان يحتاج ري (8 Features المحدثة)
        water_amount = 0
        if prediction == 1:
            # حساب الـ ETo بدقة بناءً على المنطقة المناخية المستنتجة فوريًا
            ra_lookup = {"Tropical": 30, "Arid": 33, "Temperate": 22, "Semi-arid": 29, "Mediterranean": 26}
            ra = ra_lookup.get(zone_name, 28)
            eto = round(0.0023 * (temp + 17.8) * (9**0.5) * 0.408 * ra, 2)
            
            # جلب الـ Kc الحقيقي الخاص بالمحصول المختار من القاموس الجديد
            kc_val = CROP_KC_LOOKUP.get(crop, 1.10)
            
            X2 = np.array([[temp, hum, rain, crop_enc, zone_enc, eto, kc_val, moisture]])
            water_amount = round(float(reg_model.predict(X2)[0]), 1)

        decision = "🚿 ري الآن" if prediction == 1 else "✅ لا يحتاج ري"

        return render_template('index.html',
                               crops=CROP_LIST, soils=SOIL_LIST,
                               soil_moisture_ranges=SOIL_MOISTURE_RANGES,
                               current_crop=crop, current_soil=soil,
                               weather=weather_data, decision=decision,
                               irrigate=(prediction == 1), amount=water_amount,
                               confidence=confidence,
                               moisture_value=moisture,
                               sm_pct=round(moisture * 100, 1),
                               mad_pct=round(mad * 100, 1))

    except Exception as e:
        print(f"Predict error: {e}")
        return f"Internal Error: {str(e)}"

# ─────────────────────────────────────────────
# ROUTE: توصية المحاصيل (10 Features المحدثة والمطابقة لترتيب الـ Columns في التدريب)
# ─────────────────────────────────────────────
@app.route('/get_recommendation', methods=['POST'])
def get_recommendation():
    try:
        city = request.form.get('city')
        soil = request.form.get('soil')
        N    = float(request.form.get('n_val', 80))
        P    = float(request.form.get('p_val', 45))
        K    = float(request.form.get('k_val', 80))

        # جلب الطقس
        w = fetch_weather(city=city)
        if not w:
            return render_template('recommend.html',
                                   soils=SOIL_LIST, selected_soil=soil,
                                   error="⚠️ تعذر جلب الطقس")

        soil_enc = encoders['Soil_Type'].transform([soil])[0]

        # الحسابات الإحصائية للـ NPK المضافة للـ 10 features المحدثة لضمان استقرار الدقة
        N_P_ratio = N / (P + 1)
        N_K_ratio = N / (K + 1)
        NPK_total = N + P + K

        # مصفوفة المدخلات بالترتيب القياسي المطابق لملف train_models.py تماماً
        X3 = np.array([[N, P, K, w['temp'], w['hum'], w['rain'],
                        soil_enc, N_P_ratio, N_K_ratio, NPK_total]])

        # جلب أعلى 3 محاصيل مرشحة وثقة التوقع لكل منها
        prob = crop_model.predict_proba(X3)[0]
        top3_idx = np.argsort(prob)[::-1][:3]
        top3 = [
            {"crop": CROP_LIST[i], "conf": round(float(prob[i]) * 100, 1)}
            for i in top3_idx
        ]

        return render_template('recommend.html',
                               soils=SOIL_LIST, selected_soil=soil,
                               city=w['city'], top3=top3,
                               N=N, P=P, K=K)

    except Exception as e:
        print(f"Recommend error: {e}")
        return f"خطأ في المعالجة: {str(e)}"


if __name__ == '__main__':
    app.run(debug=True)
