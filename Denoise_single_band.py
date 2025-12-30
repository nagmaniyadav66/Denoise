import numpy as np
import rasterio
import os
import matplotlib.pyplot as plt
from skimage.restoration import denoise_nl_means, estimate_sigma

# -------------------------------------------------
# TRY IMPORTING QGIS (ONLY EXISTS INSIDE QGIS)
# -------------------------------------------------
try:
    from qgis.core import QgsRasterLayer, QgsProject
    QGIS_AVAILABLE = True
except ImportError:
    QGIS_AVAILABLE = False

# -------------------------------------------------
# INPUT / OUTPUT PATHS
# -------------------------------------------------
input_path = r"C:/Users/Nagmani/SATRev/Notes/data/MS1_BGR/MS1_Blue.tiff"
output_path = r"C:/Users/Nagmani/SATRev/Notes/data/MS1_BGR/MS1_Blue_denoised.tif"

# -------------------------------------------------
# READ IMAGE (SINGLE BAND)
# -------------------------------------------------
with rasterio.open(input_path) as src:
    img = src.read(1).astype(np.float32)
    profile = src.profile.copy()

print("Image loaded:", img.shape)

# -------------------------------------------------
# NORMALIZE IMAGE
# -------------------------------------------------
img_min, img_max = img.min(), img.max()
img_norm = (img - img_min) / (img_max - img_min)

# -------------------------------------------------
# ESTIMATE NOISE SIGMA
# -------------------------------------------------
sigma_est = estimate_sigma(img_norm, average_sigmas=True)
print(f"Estimated noise sigma: {sigma_est:.6f}")

# -------------------------------------------------
# NON-LOCAL MEANS DENOISING
# -------------------------------------------------
denoised_norm = denoise_nl_means(
    img_norm,
    h=1.15 * sigma_est,
    patch_size=5,
    patch_distance=6,
    fast_mode=True
)

denoised = denoised_norm * (img_max - img_min) + img_min

# -------------------------------------------------
# SAVE OUTPUT GEOTIFF
# -------------------------------------------------
profile.update(dtype=rasterio.float32, count=1)
os.makedirs(os.path.dirname(output_path), exist_ok=True)

with rasterio.open(output_path, "w", **profile) as dst:
    dst.write(denoised.astype(np.float32), 1)

print("Denoised image saved:", output_path)

# -------------------------------------------------
# LOAD INTO QGIS (ONLY IF RUN INSIDE QGIS)
# -------------------------------------------------
if QGIS_AVAILABLE:
    in_layer = QgsRasterLayer(input_path, "Original Blue Band")
    out_layer = QgsRasterLayer(output_path, "Denoised Blue Band")

    if in_layer.isValid():
        QgsProject.instance().addMapLayer(in_layer)

    if out_layer.isValid():
        QgsProject.instance().addMapLayer(out_layer)

    print("Layers loaded into QGIS")
else:
    print("QGIS not available → skipping layer loading")

# -------------------------------------------------
# SNR CALCULATION
# -------------------------------------------------
noise_before = img - np.mean(img)
snr_before = 20 * np.log10(np.mean(img) / np.std(noise_before))

snr_after = 20 * np.log10(
    np.mean(denoised) / np.std(img - denoised)
)

print("\n--- SNR RESULTS ---")
print(f"SNR before denoising : {snr_before:.2f} dB")
print(f"SNR after denoising  : {snr_after:.2f} dB")
print(f"SNR improvement      : {snr_after - snr_before:.2f} dB")

# -------------------------------------------------
# BEFORE–AFTER DISPLAY
# -------------------------------------------------
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.title("Before (Original)")
plt.imshow(img, cmap="gray")
plt.colorbar(shrink=0.8)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("After (Denoised)")
plt.imshow(denoised, cmap="gray")
plt.colorbar(shrink=0.8)
plt.axis("off")

plt.tight_layout()
plt.show()

# -------------------------------------------------
# OPTIONAL: SAVE BEFORE–AFTER IMAGE
# -------------------------------------------------
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.title("Before")
plt.imshow(img, cmap="gray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("After")
plt.imshow(denoised, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.savefig("before_after_denoise.png", dpi=300)
plt.close()

print("Before–after comparison saved as before_after_denoise.png")
