# utils_hsi.py
import numpy as np
from PIL import Image
import tifffile as tiff
import scipy.io
import io, zipfile, os
from spectral import envi

# ---------- RGB → HSI (Hue-Saturation-Intensity) ----------
def rgb_to_hsi_pil(pil_img):
    img = np.asarray(pil_img.convert("RGB")).astype(np.float32) / 255.0
    R, G, B = img[...,0], img[...,1], img[...,2]
    num = 0.5*((R-G)+(R-B))
    den = np.sqrt((R-G)**2 + (R-B)*(G-B)) + 1e-8
    theta = np.arccos(np.clip(num/den, -1, 1))
    H = np.where(B <= G, theta, 2*np.pi - theta) / (2*np.pi)
    min_rgb = np.minimum(np.minimum(R, G), B)
    S = 1 - (3/(R+G+B+1e-8))*min_rgb
    I = (R+G+B)/3.0
    return np.stack([H, S, I], axis=-1)  # (H,W,3) in [0,1]

# ---------- Read HSI cube ----------
def read_mat_cube(mat_bytes_or_path, key='salinas_corrected'):
    if isinstance(mat_bytes_or_path, (str, os.PathLike)):
        md = scipy.io.loadmat(mat_bytes_or_path)
    else:
        md = scipy.io.loadmat(io.BytesIO(mat_bytes_or_path))
    cube = md[key].astype(np.float32)  # (H,W,B)
    return cube

def read_tif_cube(path_or_bytes):
    if isinstance(path_or_bytes, (str, os.PathLike)):
        arr = tiff.imread(path_or_bytes)
    else:
        arr = tiff.imread(io.BytesIO(path_or_bytes))
    # tif can be (B,H,W) or (H,W,B)
    if arr.ndim == 3 and arr.shape[0] < 16:  # probably (B,H,W)
        arr = np.moveaxis(arr, 0, -1)
    return arr.astype(np.float32)

def read_envi_from_zip(zip_bytes):
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    hdr = next((n for n in zf.namelist() if n.lower().endswith('.hdr')), None)
    bin_ = None
    if hdr:
        stem = hdr[:-4]
        for ext in ('.img', '.raw', '.bin', '.dat'):
            cand = stem + ext
            if cand in zf.namelist():
                bin_ = cand
                break
    if not hdr or not bin_:
        raise ValueError("Zip must contain .hdr and matching data file (.img/.raw/.bin/.dat)")

    with zf.open(hdr) as f_hdr, zf.open(bin_) as f_bin:
        # write to temp files for spectral.envi to open
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            hdr_path = os.path.join(td, os.path.basename(hdr))
            bin_path = os.path.join(td, os.path.basename(bin_))
            with open(hdr_path, 'wb') as out: out.write(f_hdr.read())
            with open(bin_path, 'wb') as out: out.write(f_bin.read())
            img = envi.open(hdr_path, bin_path)
            cube = img.load().astype(np.float32)  # (H,W,B)
    return cube

# ---------- Normalize 0..1 ----------
def normalize01(cube):
    cube = cube.astype(np.float32)
    mn, mx = cube.min(), cube.max()
    return (cube - mn) / (mx - mn + 1e-6)

# ---------- Indices (band picks per your script) ----------
def compute_indices(cube, bands_dict):
    red  = cube[:, :, bands_dict["RED"]]
    nir  = cube[:, :, bands_dict["NIR"]]
    blue = cube[:, :, bands_dict["BLUE"]]
    eps = 1e-6
    ndvi = (nir - red) / (nir + red + eps)
    savi = 1.5 * (nir - red) / (nir + red + 0.5 + eps)
    evi  = 2.5 * (nir - red) / (nir + 6.0*red - 7.5*blue + 1.0 + eps)
    return {"NDVI": ndvi.astype(np.float32), "SAVI": savi.astype(np.float32), "EVI": evi.astype(np.float32)}

# ---------- Build final feature cube (selected bands + indices) ----------
def build_feature_cube(cube, selected_bands, indices_maps):
    idx_cube = np.stack([indices_maps["NDVI"], indices_maps["SAVI"], indices_maps["EVI"]], axis=-1)
    cube_sel = cube[:, :, selected_bands]
    return np.concatenate([cube_sel, idx_cube], axis=-1).astype(np.float32)

# ---------- Patch extraction ----------
def extract_patches_and_labels(feature_cube, label_map, patch_size, stride, pad, use_gt=True, ndvi_map=None, ndvi_thresh=0.4):
    padded_cube = np.pad(feature_cube, ((pad, pad), (pad, pad), (0, 0)), mode='constant')
    padded_labels = np.pad(label_map, ((pad, pad), (pad, pad)), mode='constant')

    patches, patch_labels, centers = [], [], []
    H, W, _ = feature_cube.shape
    for i in range(pad, H + pad, stride):
        for j in range(pad, W + pad, stride):
            patch = padded_cube[i - pad:i + pad + 1, j - pad:j + pad + 1, :]
            lbl = padded_labels[i, j]
            if lbl == 0:   # drop background
                continue
            if use_gt:
                patches.append(patch); patch_labels.append(lbl - 1); centers.append((i - pad, j - pad))
            else:
                h = 1 if ndvi_map[i - pad, j - pad] >= ndvi_thresh else 0
                patches.append(patch); patch_labels.append(h); centers.append((i - pad, j - pad))
    if patches:
        patches = np.stack(patches)
    else:
        patches = np.empty((0, patch_size, patch_size, feature_cube.shape[-1]), dtype=np.float32)
    return patches, np.array(patch_labels, np.int64), centers

# ---------- Torch helpers ----------
import torch
def to_torch_inputs(patches, labels, device):
    X = torch.tensor(patches).float().permute(0, 3, 1, 2).to(device)  # (N,D,H,W)
    y = torch.tensor(labels).long().to(device)
    return X, y
