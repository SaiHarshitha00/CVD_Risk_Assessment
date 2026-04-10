# import os
# import sys
# import io
# import glob
# import time

# os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# import tensorflow as tf
# tf.get_logger().setLevel("ERROR")

# from flask import Flask, render_template, request
# from werkzeug.utils import secure_filename
# import numpy as np
# from PIL import Image
# import matplotlib
# matplotlib.use('Agg')  
# import matplotlib.pyplot as plt
# import uuid


# app = Flask(__name__)
# app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 
# UPLOAD_FOLDER = "static/uploads"
# CHART_FOLDER = "static/charts"  
# MODEL_PATH = "model/cvd_retina_model.keras"
# ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'} 

# os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# os.makedirs(CHART_FOLDER, exist_ok=True)  


# print("Loading model...")
# model = tf.keras.models.load_model(MODEL_PATH, compile=False)
# print("✓ Model loaded")

# DR_GRADE_MAP = {
#     0: "No Diabetic Retinopathy",
#     1: "Mild Diabetic Retinopathy",
#     2: "Moderate Diabetic Retinopathy",
#     3: "Severe Diabetic Retinopathy",
#     4: "Proliferative Diabetic Retinopathy"
# }
# def preprocess_image(image_path):
#     img = Image.open(image_path).convert("RGB")
#     img = img.resize((224, 224))
#     img = np.array(img) / 255.0
#     img = np.expand_dims(img, axis=0)
#     return img

# def allowed_file(filename):
#     """Check if file extension is allowed"""
#     return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# def cleanup_old_charts():
#     """Remove chart files older than 1 hour to prevent disk pollution"""
#     try:
#         chart_files = glob.glob(os.path.join(CHART_FOLDER, "*.png"))
#         current_time = time.time()
#         for filepath in chart_files:
#             if os.path.isfile(filepath):
#                 file_age = current_time - os.path.getmtime(filepath)
#                 if file_age > 3600:  # 1 hour in seconds
#                     os.remove(filepath)
#     except Exception as e:
#         print(f"Cleanup error: {e}")

# def create_bar_chart(preds):
#     """Create and save a bar chart visualization"""
#     try:
#         labels = [
#             "Diabetes",
#             "Hypertension",
#             "Vascular",
#             "Lipids",
#             "Overall CVD"
#         ]
        
#         plt.figure(figsize=(8, 5))
#         colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
#         bars = plt.bar(labels, preds, color=colors, alpha=0.8)
#         plt.ylim(0, 1)
#         plt.ylabel("Risk Probability", fontsize=12)
#         plt.xlabel("Risk Factors", fontsize=12)
#         plt.title("Predicted Cardiovascular Risk Factors", fontsize=14, fontweight='bold')
#         plt.xticks(rotation=15, ha='right')
        
#         for bar in bars:
#             height = bar.get_height()
#             plt.text(bar.get_x() + bar.get_width()/2., height,
#                     f'{height:.2f}',
#                     ha='center', va='bottom', fontsize=10)
        
#         filename = f"{uuid.uuid4().hex}.png"
#         filepath = os.path.join(CHART_FOLDER, filename)
#         plt.tight_layout()
#         plt.savefig(filepath, dpi=100, bbox_inches='tight')
#         plt.close('all') 
        
#         return f"charts/{filename}"
#     except Exception as e:
#         print(f"Chart creation error: {e}")
#         return None

# @app.route("/", methods=["GET", "POST"])
# def home():
#     cleanup_old_charts()
    
#     prediction = None
#     explanation = None 
#     image = None
#     dr_grade = None
#     dr_text = None
#     chart = None  
#     error = None 

#     if request.method == "POST":
      
#         if 'image' not in request.files:
#             error = "No file uploaded"
#             return render_template("index.html", error=error)
        
#         file = request.files["image"]
        
#         if file.filename == '':
#             error = "No file selected"
#             return render_template("index.html", error=error)
        
     
#         if not allowed_file(file.filename):
#             error = f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
#             return render_template("index.html", error=error)
      
#         try:
#             filename = secure_filename(file.filename)
#             filepath = os.path.join(UPLOAD_FOLDER, filename)
#             file.save(filepath)

#             img = preprocess_image(filepath)

#             preds = model.predict(img)[0]

#             prediction = {
#                 "Diabetes Risk": round(float(preds[0]) * 100, 2),
#                 "Hypertension Risk": round(float(preds[1]) * 100, 2),
#                 "Vascular Risk": round(float(preds[2]) * 100, 2),
#                 "Lipid Risk": round(float(preds[3]) * 100, 2),
#                 "Overall CVD Risk": round(float(preds[4]) * 100, 2),
#             }

#             explanation = [f"{key}: {value}%" for key, value in prediction.items()]

#             cvd_risk = preds[4]
#             dr_grade = min(4, max(0, int(round(cvd_risk * 4))))
#             dr_text = DR_GRADE_MAP[dr_grade]

#             chart = create_bar_chart(preds)

#             image = f"uploads/{filename}"
#         except Exception as e:
#             error = f"Processing failed: {str(e)}"
#             return render_template("index.html", error=error)
    
#     return render_template(
#         "index.html",
#         prediction=prediction,
#         explanation=explanation, 
#         image=image,
#         dr_grade=dr_grade,
#         dr_text=dr_text,
#         chart=chart, 
#         error=error  
#     )

# # ---- RUN SERVER ----
# if __name__ == "__main__":
#     print("Server running at http://127.0.0.1:5000")
#     app.run(debug=False)
import os
import glob
import time
import uuid
import json
import zipfile
import tempfile
import shutil

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
tf.get_logger().setLevel("ERROR")

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
CHART_FOLDER = os.path.join(BASE_DIR, "static", "charts")
MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "model", "cvd_model_final.keras"),
    os.path.join(BASE_DIR, "model", "cvd_retina_model.keras"),
]
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CHART_FOLDER, exist_ok=True)

MODEL_PATH = next((p for p in MODEL_CANDIDATES if os.path.exists(p)), None)
if MODEL_PATH is None:
    raise FileNotFoundError(
        "Model file not found. Expected one of: " + ", ".join(MODEL_CANDIDATES)
    )


def _strip_quantization_config(obj):
    if isinstance(obj, dict):
        obj.pop("quantization_config", None)
        for key, value in list(obj.items()):
            obj[key] = _strip_quantization_config(value)
        return obj
    if isinstance(obj, list):
        return [_strip_quantization_config(item) for item in obj]
    return obj


def load_model_with_compat(model_path):
    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except Exception as exc:
        message = str(exc)
        if "quantization_config" not in message:
            raise

        with tempfile.TemporaryDirectory() as tmp_dir:
            src_dir = os.path.join(tmp_dir, "src")
            patched_dir = os.path.join(tmp_dir, "patched")
            os.makedirs(src_dir, exist_ok=True)
            os.makedirs(patched_dir, exist_ok=True)

            with zipfile.ZipFile(model_path, "r") as zf:
                zf.extractall(src_dir)

            config_path = os.path.join(src_dir, "config.json")
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)

            config = _strip_quantization_config(config)

            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config, f)

            patched_model_path = os.path.join(tmp_dir, "patched_model.keras")
            with zipfile.ZipFile(patched_model_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for root, _, files in os.walk(src_dir):
                    for file_name in files:
                        file_path = os.path.join(root, file_name)
                        arcname = os.path.relpath(file_path, src_dir)
                        zf.write(file_path, arcname)

            return tf.keras.models.load_model(patched_model_path, compile=False)

print("Loading model...")
model = load_model_with_compat(MODEL_PATH)
print("✓ Model loaded")

DR_GRADE_MAP = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}

# ---------- HELPERS ----------

def preprocess_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_risk_level(val):
    if val < 0.3:
        return "Low", "#28a745"
    elif val < 0.6:
        return "Moderate", "#fd7e14"
    else:
        return "High", "#dc3545"

def cleanup_old_charts():
    files = glob.glob(os.path.join(CHART_FOLDER, "*.png"))
    now = time.time()
    for f in files:
        if now - os.path.getmtime(f) > 3600:
            os.remove(f)

def create_chart(preds):
    labels = ["Diabetes", "Hypertension", "Vascular", "Lipids", "CVD"]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']

    plt.figure(figsize=(7, 4))
    bars = plt.bar(labels, preds, color=colors)
    plt.ylim(0, 1)
    plt.title("Risk Distribution")

    for bar in bars:
        y = bar.get_height()
        plt.text(bar.get_x()+bar.get_width()/2, y, f"{y:.2f}", ha='center')

    filename = f"{uuid.uuid4().hex}.png"
    path = os.path.join(CHART_FOLDER, filename)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    return f"charts/{filename}"

# ---------- ROUTE ----------

@app.route("/", methods=["GET", "POST"])
def home():
    cleanup_old_charts()

    prediction = None
    overall = None
    image = None
    dr_grade = None
    dr_text = None
    chart = None
    error = None

    if request.method == "POST":
        if "image" not in request.files:
            return render_template("index.html", error="No file uploaded")

        file = request.files["image"]

        if file.filename == "":
            return render_template("index.html", error="No file selected")

        if not allowed_file(file.filename):
            return render_template("index.html", error="Invalid file type")

        try:
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            img = preprocess_image(filepath)

            preds = model.predict(img)

            # handle both outputs safely
            if isinstance(preds, list):
                preds = preds[0][0]
            else:
                preds = preds[0]

            labels = ["Diabetes", "Hypertension", "Vascular", "Lipids", "CVD"]

            prediction = []
            for i, val in enumerate(preds):
                level, color = get_risk_level(val)
                prediction.append({
                    "name": labels[i],
                    "percent": int(val * 100),
                    "level": level,
                    "color": color
                })

            overall = prediction[-1]

            cvd_risk = preds[4]
            dr_grade = min(4, int(round(cvd_risk * 4)))
            dr_text = DR_GRADE_MAP[dr_grade]

            chart = create_chart(preds)
            image = f"uploads/{filename}"

        except Exception as e:
            return render_template("index.html", error=str(e))

    return render_template("index.html",
                           prediction=prediction,
                           overall=overall,
                           image=image,
                           dr_grade=dr_grade,
                           dr_text=dr_text,
                           chart=chart,
                           error=error)

# ---------- RUN ----------

if __name__ == "__main__":
    app.run(debug=True)