import os
import io
import json
import base64
import logging
import concurrent.futures
from datetime import datetime

import numpy as np
from flask import Flask, request, jsonify, render_template, redirect, url_for, flash
from flask_login import (
    LoginManager,
    UserMixin,
    login_user,
    logout_user,
    login_required,
    current_user,
)
from werkzeug.security import generate_password_hash, check_password_hash
from PIL import Image
from bson.objectid import ObjectId
import pymongo
from google import genai

# ── logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "aquascan-secret-key-change-in-production")

# ── MongoDB connection ─────────────────────────────────────────────────────────
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB_NAME = os.environ.get("MONGO_DB_NAME", "aquascan_ai")

try:
    mongo_client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    mongo_client.server_info()  # Force connection check
    db = mongo_client[MONGO_DB_NAME]
    users_collection = db["users"]
    predictions_collection = db["predictions"]

    # Create unique index on email
    users_collection.create_index("email", unique=True)
    logger.info(f"Connected to MongoDB: {MONGO_DB_NAME}")
except Exception as e:
    logger.error(f"MongoDB connection failed: {e}")
    db = None
    users_collection = None
    predictions_collection = None

# ── Gemini API setup ───────────────────────────────────────────────────────────
# IMPORTANT: set GEMINI_API_KEY as an environment variable — never hardcode it.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
gemini_client = None
if not GEMINI_API_KEY:
    logger.warning("GEMINI_API_KEY is not set. Chatbot will be unavailable.")
else:
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        logger.info("Initialized Gemini API Client.")
    except Exception as e:
        logger.error(f"Failed to initialize Gemini Client: {e}")

# ── Flask-Login setup ──────────────────────────────────────────────────────────
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message_category = "info"


class User(UserMixin):
    """User class for Flask-Login backed by MongoDB."""

    def __init__(self, user_data):
        self.id = str(user_data["_id"])
        self.name = user_data["name"]
        self.email = user_data["email"]
        self.created_at = user_data.get("created_at", datetime.utcnow())


@login_manager.user_loader
def load_user(user_id):
    if users_collection is None:
        return None
    try:
        user_data = users_collection.find_one({"_id": ObjectId(user_id)})
        if user_data:
            return User(user_data)
    except Exception:
        pass
    return None


# ── constants ──────────────────────────────────────────────────────────────────
# Fish detection model classes (MobileNetV2 binary classifier)
FISH_CLASSES = ["Fish", "Not_Fish"]
FISH_CONFIDENCE_THRESHOLD = 0.65  # Minimum confidence to accept fish detection

# Disease classification classes (ResNet-50)
DISEASE_CLASS_NAMES = [
    "Aeromoniasis",
    "Bacterial Gill Disease",
    "Bacterial Red Disease",
    "Healthy Fish",
    "Parasitic Diseases",
    "Saprolegniasis",
    "White Tail Disease",
]

# Extended info shown in the UI for each class
CLASS_INFO = {
    "Aeromoniasis": {
        "type": "Bacterial",
        "severity": "High",
        "description": "Caused by Aeromonas bacteria. Shows haemorrhagic spots, ulcers, and fin rot. Highly contagious in overcrowded conditions.",
        "treatment": "Antibiotics (e.g., Oxytetracycline), water quality improvement, quarantine of infected fish.",
        "color": "#ef4444",
        "icon": "🦠",
    },
    "Bacterial Gill Disease": {
        "type": "Bacterial",
        "severity": "Medium",
        "description": "Affects the gills causing clubbing, proliferation, and fusion of gill lamellae. Fish show laboured breathing and swim near the surface.",
        "treatment": "Salt baths, improved water oxygenation, and antibacterial treatments.",
        "color": "#f97316",
        "icon": "🫧",
    },
    "Bacterial Red Disease": {
        "type": "Bacterial",
        "severity": "High",
        "description": "Characterised by red haemorrhagic streaks on body and fins. Can cause rapid mortality if untreated.",
        "treatment": "Antibiotic therapy, isolation of sick fish, and disinfection of tanks.",
        "color": "#dc2626",
        "icon": "🔴",
    },
    "Healthy Fish": {
        "type": "Healthy",
        "severity": "None",
        "description": "No signs of disease detected. Fish appears healthy with normal coloration and behaviour.",
        "treatment": "Maintain good water quality, balanced diet, and routine health monitoring.",
        "color": "#22c55e",
        "icon": "✅",
    },
    "Parasitic Diseases": {
        "type": "Parasitic",
        "severity": "Medium",
        "description": "Caused by external or internal parasites such as Ichthyophthirius (Ich), flukes, or anchor worms. Symptoms include flashing, white spots, and scratching.",
        "treatment": "Anti-parasitic medications (e.g., Formalin, Copper sulphate), salt baths.",
        "color": "#a855f7",
        "icon": "🐛",
    },
    "Saprolegniasis": {
        "type": "Fungal",
        "severity": "Medium",
        "description": "Fungal infection caused by Saprolegnia species. Appears as white/grey cotton-like growth on skin, fins, or eggs.",
        "treatment": "Salt baths, Malachite green (where legal), improved tank hygiene.",
        "color": "#6366f1",
        "icon": "🍄",
    },
    "White Tail Disease": {
        "type": "Viral",
        "severity": "High",
        "description": "Viral disease causing whitening of the tail and posterior region. High mortality rate in juvenile fish.",
        "treatment": "No direct cure; biosecurity measures, culling infected stock, disinfection.",
        "color": "#64748b",
        "icon": "🐟",
    },
}

# ── model paths ────────────────────────────────────────────────────────────────
FISH_MODEL_PATH = os.environ.get("FISH_MODEL_PATH", "nn/fish_model_advanced.h5")
DISEASE_MODEL_PATH = os.environ.get("DISEASE_MODEL_PATH", "model/fish_disease_classifier_resnet50.h5")
NUM_DISEASE_CLASSES = len(DISEASE_CLASS_NAMES)

# ==============================================================================
# STEP 1: Fish Detection Model (TensorFlow / Keras — MobileNetV2)
# ==============================================================================
import tensorflow as tf

def load_fish_detector(path: str):
    """Load the Keras MobileNetV2-based fish-vs-not-fish classifier."""
    logger.info(f"Loading fish detection model from {path} …")
    model = tf.keras.models.load_model(path)
    logger.info("Fish detection model loaded successfully.")
    return model

# TF preprocessing for MobileNetV2 (224×224, scaled to [-1, 1])
def preprocess_for_fish_detector(image: Image.Image) -> np.ndarray:
    """Preprocess a PIL image for the MobileNetV2 fish detector."""
    img = image.resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    # MobileNetV2 expects values in [-1, 1] when using tf.keras.applications preprocessing
    # but since the model was trained with rescale=1/255, we keep [0, 1]
    return np.expand_dims(arr, axis=0)

# ==============================================================================
# STEP 2: Disease Classification Model (PyTorch — ResNet-50)
# ==============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import h5py

# PyTorch preprocessing (same as test_transform used in training)
disease_preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def load_disease_model(path: str) -> torch.nn.Module:
    """Load the PyTorch ResNet-50 disease classifier from an h5py weight file."""
    logger.info(f"Loading disease classification model from {path} …")
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_DISEASE_CLASSES)

    # The .h5 file was saved with h5py storing each parameter as a dataset
    with h5py.File(path, "r") as f:
        state_dict_np = {k: f[k][()] for k in f.keys()}

    state_dict = {k: torch.tensor(v) for k, v in state_dict_np.items()}
    model.load_state_dict(state_dict)
    model.eval()
    logger.info("Disease classification model loaded successfully.")
    return model


# ── Load both models at startup ───────────────────────────────────────────────
logger.info("=" * 60)
logger.info("Loading models …")

# Fish detector (TensorFlow)
fish_model = load_fish_detector(FISH_MODEL_PATH)

# Disease classifier (PyTorch)
torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"PyTorch device: {torch_device}")
disease_model = load_disease_model(DISEASE_MODEL_PATH)
disease_model = disease_model.to(torch_device)

logger.info("All models loaded. Ready to serve.")
logger.info("=" * 60)

# ==============================================================================
# ROUTES — Authentication
# ==============================================================================

@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        # Validation
        errors = []
        if not name or len(name) < 2:
            errors.append("Name must be at least 2 characters.")
        if not email or "@" not in email:
            errors.append("Please enter a valid email address.")
        if not password or len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if password != confirm_password:
            errors.append("Passwords do not match.")

        if users_collection is None:
            errors.append("Database is unavailable. Please try again later.")

        if errors:
            for err in errors:
                flash(err, "error")
            return render_template("register.html", name=name, email=email)

        # Check if user already exists
        existing_user = users_collection.find_one({"email": email})
        if existing_user:
            flash("An account with this email already exists.", "error")
            return render_template("register.html", name=name, email=email)

        # Create user
        try:
            user_doc = {
                "name": name,
                "email": email,
                "password_hash": generate_password_hash(password),
                "created_at": datetime.utcnow(),
            }
            result = users_collection.insert_one(user_doc)
            user_doc["_id"] = result.inserted_id
            user = User(user_doc)
            login_user(user)
            flash("Account created successfully! Welcome to AquaScan AI.", "success")
            return redirect(url_for("index"))
        except pymongo.errors.DuplicateKeyError:
            flash("An account with this email already exists.", "error")
            return render_template("register.html", name=name, email=email)
        except Exception as e:
            logger.exception("Registration error")
            flash("An error occurred during registration. Please try again.", "error")
            return render_template("register.html", name=name, email=email)

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if users_collection is None:
            flash("Database is unavailable. Please try again later.", "error")
            return render_template("login.html", email=email)

        if not email or not password:
            flash("Please enter both email and password.", "error")
            return render_template("login.html", email=email)

        user_data = users_collection.find_one({"email": email})
        if user_data and check_password_hash(user_data["password_hash"], password):
            user = User(user_data)
            login_user(user, remember=True)
            flash(f"Welcome back, {user.name}!", "success")
            next_page = request.args.get("next")
            return redirect(next_page or url_for("index"))
        else:
            flash("Invalid email or password.", "error")
            return render_template("login.html", email=email)

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    # Fetch user's prediction history
    history = []
    if predictions_collection is not None:
        history = list(
            predictions_collection.find({"user_id": current_user.id})
            .sort("created_at", -1)
            .limit(20)
        )
    return render_template("dashboard.html", history=history)


# ==============================================================================
# ROUTES — Pages
# ==============================================================================

@app.route("/")
def index():
    return render_template(
        "index.html",
        class_names=DISEASE_CLASS_NAMES,
        class_info=CLASS_INFO,
    )


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part in the request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    allowed_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ext = os.path.splitext(file.filename.lower())[1]
    if ext not in allowed_ext:
        return jsonify({"error": f"Unsupported file type: {ext}"}), 400

    try:
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Build base64 thumbnail for preview in response
        thumb = image.copy()
        thumb.thumbnail((400, 400))
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=85)
        img_b64 = base64.b64encode(buf.getvalue()).decode()

        # ─────────────────────────────────────────────────────────────
        # STEP 1 — Fish Detection (TensorFlow / MobileNetV2)
        # ─────────────────────────────────────────────────────────────
        fish_input = preprocess_for_fish_detector(image)
        fish_preds = fish_model.predict(fish_input, verbose=0)

        # The model outputs 2 logits via softmax (or sigmoid)
        if fish_preds.shape[-1] == 2:
            # Softmax output — class 0 = Fish, class 1 = Not_Fish (alphabetical from ImageFolder)
            fish_prob = float(fish_preds[0][0])       # probability of "Fish"
            not_fish_prob = float(fish_preds[0][1])    # probability of "Not Fish"
        else:
            # Single sigmoid output
            fish_prob = 1.0 - float(fish_preds[0][0])
            not_fish_prob = float(fish_preds[0][0])

        is_fish = fish_prob > not_fish_prob and fish_prob >= FISH_CONFIDENCE_THRESHOLD

        logger.info(
            f"Fish detection — Fish: {fish_prob:.4f}, Not Fish: {not_fish_prob:.4f}, "
            f"is_fish={is_fish}"
        )

        # If NOT a fish → return early with rejection
        if not is_fish:
            # Save to history if user logged in
            _save_prediction(
                is_fish=False,
                fish_confidence=round(not_fish_prob * 100, 2),
                predicted_class=None,
                confidence=None,
            )
            return jsonify({
                "success": True,
                "is_fish": False,
                "fish_confidence": round(not_fish_prob * 100, 2),
                "message": "The uploaded image does not appear to be a fish. Please upload a clear image of a fish for disease analysis.",
                "image_preview": img_b64,
            })

        # ─────────────────────────────────────────────────────────────
        # STEP 2 — Disease Classification (PyTorch / ResNet-50)
        # ─────────────────────────────────────────────────────────────
        tensor = disease_preprocess(image).unsqueeze(0).to(torch_device)
        with torch.no_grad():
            logits = disease_model(tensor)
            probs = F.softmax(logits, dim=1).cpu().squeeze().numpy()

        top_idx = int(np.argmax(probs))
        predicted_class = DISEASE_CLASS_NAMES[top_idx]
        confidence = float(probs[top_idx])

        # Build full probability breakdown sorted by confidence
        prob_list = sorted(
            [{"class": DISEASE_CLASS_NAMES[i], "probability": float(probs[i])} for i in range(NUM_DISEASE_CLASSES)],
            key=lambda x: x["probability"],
            reverse=True,
        )

        info = CLASS_INFO.get(predicted_class, {})

        # Save to history if user logged in
        _save_prediction(
            is_fish=True,
            fish_confidence=round(fish_prob * 100, 2),
            predicted_class=predicted_class,
            confidence=round(confidence * 100, 2),
        )

        return jsonify({
            "success": True,
            "is_fish": True,
            "fish_confidence": round(fish_prob * 100, 2),
            "predicted_class": predicted_class,
            "confidence": confidence,
            "confidence_pct": round(confidence * 100, 2),
            "probabilities": prob_list,
            "disease_type": info.get("type", "Unknown"),
            "severity": info.get("severity", "Unknown"),
            "description": info.get("description", ""),
            "treatment": info.get("treatment", ""),
            "color": info.get("color", "#6366f1"),
            "icon": info.get("icon", "🐟"),
            "image_preview": img_b64,
        })

    except Exception as e:
        logger.exception("Prediction failed")
        return jsonify({"error": str(e)}), 500


def _save_prediction(is_fish, fish_confidence, predicted_class, confidence):
    """Save prediction result to MongoDB if user is logged in."""
    if not current_user.is_authenticated or predictions_collection is None:
        return
    try:
        predictions_collection.insert_one({
            "user_id": current_user.id,
            "is_fish": is_fish,
            "fish_confidence": fish_confidence,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "created_at": datetime.utcnow(),
        })
    except Exception as e:
        logger.warning(f"Failed to save prediction: {e}")


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "models": {
            "fish_detector": "MobileNetV2 (TensorFlow)",
            "disease_classifier": "ResNet-50 (PyTorch)",
        },
        "disease_classes": DISEASE_CLASS_NAMES,
        "device": str(torch_device),
        "database": "connected" if db is not None else "disconnected",
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "No message provided"}), 400

    user_message = data["message"]

    if not gemini_client:
        return jsonify({"error": "Chatbot is currently unavailable due to configuration issues."}), 503

    try:
        system_instruction = (
            "You are AquaBot, an expert AI assistant specializing in ornamental fish, aquaculture, "
            "fish diseases, fish care, and water quality. Keep your answers concise, friendly, and helpful. "
            "Format your answers using Markdown for readability. "
            "If the user asks something completely unrelated to fish, aquaculture, or the AquaScan AI app, "
            "politely decline to answer and remind them of your specific expertise."
        )

        prompt = f"{system_instruction}\n\nUser query: {user_message}"

        # Run the Gemini API call in a thread so we can enforce a hard timeout.
        # The google-genai SDK does not expose per-request timeout on generate_content,
        # so concurrent.futures is the reliable cross-version alternative.
        def _call_gemini():
            return gemini_client.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=prompt,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_call_gemini)
            try:
                response = future.result(timeout=25)  # 25-second hard limit
            except concurrent.futures.TimeoutError:
                logger.warning("Gemini API call timed out after 25 seconds")
                return jsonify({"error": "AquaBot took too long to respond. Please try again."}), 504

        return jsonify({"reply": response.text})

    except Exception as e:
        logger.exception("Gemini API error: %s", e)
        return jsonify({"error": "Sorry, I encountered an error connecting to my AI brain. Please try again later."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
