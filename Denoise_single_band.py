import numpy as np
import rasterio
from skimage.restoration import denoise_nl_means, estimate_sigma
from qgis.core import QgsRasterLayer, QgsProject

# -------------------------------------------------
# 1. INPUT / OUTPUT PATHS
# -------------------------------------------------
input_path = r"C:/Users/Nagmani/SATRev/Notes/data/Images/MS1_colorbalance.tiff"
output_path = r"C:/Users/Nagmani/SATRev/Notes/data/Images/MS1_denoised.tif"

# -------------------------------------------------
# 2. READ IMAGE WITH GEO INFO
# -------------------------------------------------
with rasterio.open(input_path) as src:
    img = src.read(1).astype(np.float32)   # single band
    profile = src.profile.copy()

print("Image loaded:", img.shape)

# -------------------------------------------------
# 3. NORMALIZE IMAGE
# -------------------------------------------------
img_min, img_max = img.min(), img.max()
img_norm = (img - img_min) / (img_max - img_min)

# -------------------------------------------------
# 4. ESTIMATE NOISE SIGMA
# -------------------------------------------------
sigma_est = estimate_sigma(img_norm, average_sigmas=True)
print(f"Estimated noise sigma: {sigma_est:.6f}")

# -------------------------------------------------
# 5. NON-LOCAL MEANS DENOISING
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
# 6. SAVE OUTPUT GEOTIFF
# -------------------------------------------------
profile.update(dtype=rasterio.float32, count=1)

with rasterio.open(output_path, "w", **profile) as dst:
    dst.write(denoised.astype(np.float32), 1)

print("Denoised image saved:", output_path)

# -------------------------------------------------
# 7. LOAD BOTH RASTERS INTO QGIS
# -------------------------------------------------
input_layer = QgsRasterLayer(input_path, "Original Image")
denoised_layer = QgsRasterLayer(output_path, "Denoised Image")

if input_layer.isValid():
    QgsProject.instance().addMapLayer(input_layer)

if denoised_layer.isValid():
    QgsProject.instance().addMapLayer(denoised_layer)

print("Both layers loaded into QGIS")

# -------------------------------------------------
# 8. SNR CALCULATION (OPTIONAL LOG)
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
