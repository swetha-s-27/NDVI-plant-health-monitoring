# app.py
import os, io, base64
import matplotlib
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
from PIL import Image
import torch
import scipy.io as sio

from model_def import Hybrid3DCNN_SSTN
from utils_hsi import (
    rgb_to_hsi_pil, read_mat_cube, read_tif_cube, read_envi_from_zip,
    normalize01, compute_indices, build_feature_cube
)

# ---------------- Config ----------------
UPLOAD_DIR = "uploads"
WEIGHTS_DIR = "Weights"
os.makedirs(UPLOAD_DIR, exist_ok=True)

PATCH_SIZE = 7
PAD = PATCH_SIZE // 2
STRIDE = PATCH_SIZE
TOP_K_BANDS = 15
BANDS_FOR_VI = {"RED": 30, "NIR": 50, "BLUE": 10}

device = 'cuda' if torch.cuda.is_available() else 'cpu'
app = Flask(__name__)
CORS(app)

# ---------------- Load model ----------------
in_depth_final = TOP_K_BANDS + 3
health_model = Hybrid3DCNN_SSTN(in_depth=in_depth_final, num_classes=2, patch_size=PATCH_SIZE).to(device)
health_model.load_state_dict(
    torch.load(os.path.join(WEIGHTS_DIR, "salinas_health_cls_sstn.pth"), map_location=device)
)

health_model.eval()


# ---------------- Helpers ----------------
def _figure_to_base64(img_arr):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
    fig = Figure(figsize=(4, 3), dpi=150)
    ax = fig.add_subplot(111)
    im = ax.imshow(img_arr, vmin=-1, vmax=1)
    ax.axis('off')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    png_bytes = io.BytesIO()
    FigureCanvas(fig).print_png(png_bytes)
    return base64.b64encode(png_bytes.getvalue()).decode('ascii')


def _select_topk_bands_by_variance(cube, k=TOP_K_BANDS):
    var = cube.reshape(-1, cube.shape[-1]).var(axis=0)
    return np.argsort(var)[::-1][:k]


def _predict_health_from_feature_patches(feature_cube):
    H, W, D = feature_cube.shape
    pad = PAD
    stride = STRIDE
    padded = np.pad(feature_cube, ((pad, pad), (pad, pad), (0, 0)), mode='constant')
    preds_map = np.zeros((H, W), dtype=np.float32)
    counts = np.zeros((H, W), dtype=np.float32)

    tiles, coords = [], []
    for i in range(pad, H + pad, stride):
        for j in range(pad, W + pad, stride):
            patch = padded[i - pad:i + pad + 1, j - pad:j + pad + 1, :]
            if patch.shape[0] == PATCH_SIZE and patch.shape[1] == PATCH_SIZE:
                tiles.append(patch)
                coords.append((i - pad, j - pad))
    if not tiles:
        return None

    X = torch.tensor(np.stack(tiles)).float().permute(0, 3, 1, 2).to(device)
    with torch.no_grad():
        logits = health_model(X)
        prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

    for (y, x), p in zip(coords, prob):
        preds_map[y, x] += p
        counts[y, x] += 1.0
    preds_map = np.divide(preds_map, np.maximum(counts, 1), out=np.zeros_like(preds_map), where=counts > 0)
    return preds_map


# ---------------- Routes ----------------
@app.route('/')
def home():
    return render_template("index.html", prediction=None)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    fname = f.filename.lower()
    save_path = os.path.join(UPLOAD_DIR, f.filename)
    f.save(save_path)

    # ---------- Case A: RGB ----------
    if fname.endswith((".jpg", ".jpeg", ".png")):
        pil = Image.open(save_path).convert("RGB")
        hsi = rgb_to_hsi_pil(pil)
        proxy = float(np.clip((hsi[..., 1] * 0.7 + hsi[..., 2] * 0.3).mean(), 0, 1))
        verdict = "Healthy plants" if proxy >= 0.4 else "Stressed (Possibly Fungal, viral or Abiotic stress)"
        return jsonify({
            "prediction": verdict,
            "details": {"proxy_score_0to1": round(proxy, 3), "note": "True NDVI needs NIR; this is RGB proxy."}
        })

    # ---------- Case B: HSI ----------
    try:
        if fname.endswith(".mat"):
            try:
                cube = read_mat_cube(save_path, key='salinas_corrected')
            except Exception:
                data = sio.loadmat(save_path)
                # pick first ndarray with 3D shape
                cube = None
                for v in data.values():
                    if isinstance(v, np.ndarray) and v.ndim == 3:
                        cube = v
                        break
                if cube is None:
                    return jsonify({"error": "No valid 3D array in .mat file"}), 400

        elif fname.endswith((".tif", ".tiff")):
            cube = read_tif_cube(save_path)

        elif fname.endswith(".zip"):
            cube = read_envi_from_zip(save_path)

        else:
            return jsonify({"error": "Unsupported file type"}), 400

    except Exception as e:
        return jsonify({"error": f"Failed to read HSI: {str(e)}"}), 400

    cube = normalize01(cube)

    try:
        indices = compute_indices(cube, BANDS_FOR_VI)
    except Exception as e:
        indices = {}
        print("Index computation failed:", str(e))

    sel = _select_topk_bands_by_variance(cube, TOP_K_BANDS)
    feature_cube = build_feature_cube(cube, sel, indices)

    prob_map = _predict_health_from_feature_patches(feature_cube)
    if prob_map is None:
        return jsonify({"error": "Could not create patches for inference"}), 400

    healthy_prob_mean = float(np.nanmean(prob_map))
    verdict = "Healthy" if healthy_prob_mean >= 0.4 else "Stressed"

    try:
        previews = {}
        if "NDVI" in indices:
            previews["ndvi_png_base64"] = _figure_to_base64(indices["NDVI"])
        previews["health_prob_png_base64"] = _figure_to_base64(prob_map)
    except Exception:
        previews = {}

    return jsonify({
        "prediction": verdict,
        "details": {
            "healthy_prob_mean": round(healthy_prob_mean, 3),
            "topk_bands": sel.tolist(),
            "note": "Verdict from SSTN health model"
        },
        "previews": previews
    })


if __name__ == "__main__":
    app.run(debug=True)
