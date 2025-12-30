import numpy as np
import rasterio
import os
import matplotlib.pyplot as plt
from skimage.restoration import denoise_nl_means, estimate_sigma

# -------------------------------------------------
# TRY IMPORTING QGIS (OPTIONAL)
# -------------------------------------------------
try:
    from qgis.core import QgsRasterLayer, QgsProject
    QGIS_AVAILABLE = True
except ImportError:
    QGIS_AVAILABLE = False

# -------------------------------------------------
# PNG SAVE LOCATION (EXEC-SAFE)
# -------------------------------------------------
png_dir = os.getcwd()

# -------------------------------------------------
# INPUT PATHS (SEPARATE BAND FILES)
# -------------------------------------------------
red_path   = r"C:/Users/Nagmani/SATRev/Notes/data/MS1_BGR/MS3_Red.tiff"
green_path = r"C:/Users/Nagmani/SATRev/Notes/data/MS1_BGR/MS2_Green.tiff"
blue_path  = r"C:/Users/Nagmani/SATRev/Notes/data/MS1_BGR/MS1_Blue.tiff"

out_dir = r"C:/Users/Nagmani/SATRev/Notes/data/MS1_BGR"
os.makedirs(out_dir, exist_ok=True)

# -------------------------------------------------
# OUTPUT TIFF PATHS
# -------------------------------------------------
red_d_path   = os.path.join(out_dir, "Red_denoised.tif")
green_d_path = os.path.join(out_dir, "Green_denoised.tif")
blue_d_path  = os.path.join(out_dir, "Blue_denoised.tif")

rgb_orig_path     = os.path.join(out_dir, "RGB_original.tif")
rgb_denoised_path = os.path.join(out_dir, "RGB_denoised.tif")

# -------------------------------------------------
# READ SINGLE BAND
# -------------------------------------------------
def read_band(path):
    with rasterio.open(path) as src:
        band = src.read(1).astype(np.float32)
        profile = src.profile.copy()
    return band, profile

red, profile = read_band(red_path)
green, _ = read_band(green_path)
blue, _ = read_band(blue_path)

print("Bands loaded:", red.shape, green.shape, blue.shape)

# -------------------------------------------------
# DENOISE FUNCTION (UNCHANGED LOGIC)
# -------------------------------------------------
def denoise_band(band):
    bmin, bmax = band.min(), band.max()
    band_norm = (band - bmin) / (bmax - bmin)

    sigma = estimate_sigma(band_norm, average_sigmas=True)

    den_norm = denoise_nl_means(
        band_norm,
        h=1.15 * sigma,
        patch_size=5,
        patch_distance=6,
        fast_mode=True
    )

    den = den_norm * (bmax - bmin) + bmin
    return den, sigma

# -------------------------------------------------
# DENOISE EACH BAND
# -------------------------------------------------
red_d, sigma_r = denoise_band(red)
green_d, sigma_g = denoise_band(green)
blue_d, sigma_b = denoise_band(blue)

print(f"Sigma Red   : {sigma_r:.6f}")
print(f"Sigma Green : {sigma_g:.6f}")
print(f"Sigma Blue  : {sigma_b:.6f}")

# -------------------------------------------------
# SAVE DENOISED SINGLE BANDS
# -------------------------------------------------
single_profile = profile.copy()
single_profile.update(count=1, dtype=rasterio.float32)

with rasterio.open(red_d_path, "w", **single_profile) as dst:
    dst.write(red_d, 1)

with rasterio.open(green_d_path, "w", **single_profile) as dst:
    dst.write(green_d, 1)

with rasterio.open(blue_d_path, "w", **single_profile) as dst:
    dst.write(blue_d, 1)

print("Saved denoised R, G, B bands")

# -------------------------------------------------
# STACK RGB
# -------------------------------------------------
rgb_orig = np.stack([red, green, blue], axis=0)
rgb_denoised = np.stack([red_d, green_d, blue_d], axis=0)

# -------------------------------------------------
# SAVE RGB ORIGINAL & DENOISED
# -------------------------------------------------
rgb_profile = profile.copy()
rgb_profile.update(count=3, dtype=rasterio.float32)

with rasterio.open(rgb_orig_path, "w", **rgb_profile) as dst:
    dst.write(rgb_orig)

with rasterio.open(rgb_denoised_path, "w", **rgb_profile) as dst:
    dst.write(rgb_denoised)

print("Saved RGB original and RGB denoised")

# -------------------------------------------------
# LOAD OUTPUTS INTO QGIS
# -------------------------------------------------
if QGIS_AVAILABLE:
    QgsProject.instance().addMapLayer(QgsRasterLayer(red_path, "Red Original"))
    QgsProject.instance().addMapLayer(QgsRasterLayer(red_d_path, "Red Denoised"))

    QgsProject.instance().addMapLayer(QgsRasterLayer(green_path, "Green Original"))
    QgsProject.instance().addMapLayer(QgsRasterLayer(green_d_path, "Green Denoised"))

    QgsProject.instance().addMapLayer(QgsRasterLayer(blue_path, "Blue Original"))
    QgsProject.instance().addMapLayer(QgsRasterLayer(blue_d_path, "Blue Denoised"))

    QgsProject.instance().addMapLayer(QgsRasterLayer(rgb_orig_path, "RGB Original"))
    QgsProject.instance().addMapLayer(QgsRasterLayer(rgb_denoised_path, "RGB Denoised"))

    print("All R/G/B + RGB layers loaded into QGIS")

# -------------------------------------------------
# SNR CALCULATION (UNCHANGED)
# -------------------------------------------------
def snr(before, after):
    return 20 * np.log10(np.mean(after) / np.std(before - after))

print("\n--- SNR RESULTS ---")
print(f"Red   SNR improvement : {snr(red, red_d):.2f} dB")
print(f"Green SNR improvement : {snr(green, green_d):.2f} dB")
print(f"Blue  SNR improvement : {snr(blue, blue_d):.2f} dB")

# -------------------------------------------------
# BAND-WISE BEFORE / AFTER (SAVE + DISPLAY)
# -------------------------------------------------
plt.figure(figsize=(12, 8))

bands = [("Red", red, red_d),
         ("Green", green, green_d),
         ("Blue", blue, blue_d)]

for i, (name, orig, den) in enumerate(bands):
    plt.subplot(3, 2, 2*i + 1)
    plt.title(f"{name} Original")
    plt.imshow(orig, cmap="gray")
    plt.axis("off")

    plt.subplot(3, 2, 2*i + 2)
    plt.title(f"{name} Denoised")
    plt.imshow(den, cmap="gray")
    plt.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(png_dir, "RGB_bandwise_before_after.png"), dpi=300)
plt.show()
plt.close()

# -------------------------------------------------
# RGB BEFORE / AFTER (SAVE + DISPLAY)
# -------------------------------------------------
rgb_disp = np.transpose(rgb_orig, (1, 2, 0))
rgb_den_disp = np.transpose(rgb_denoised, (1, 2, 0))

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title("RGB Original")
plt.imshow(rgb_disp / rgb_disp.max())
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("RGB Denoised")
