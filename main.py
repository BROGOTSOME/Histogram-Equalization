import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Ensure directories exist
os.makedirs("images", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load the input image (grayscale)
img = cv2.imread("images/input.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Input image not found! Place your image in 'images/input.jpg'")
    exit()

# ---- 1. Original Histogram ----
plt.figure(figsize=(10,4))
plt.hist(img.ravel(), 256, [0,256], color='gray')
plt.title("Original Histogram")
plt.savefig("results/hist_before.png")
plt.close()

# ---- 2. Global Histogram Equalization ----
equalized = cv2.equalizeHist(img)
cv2.imwrite("images/output_equalized.jpg", equalized)

# ---- 3. CLAHE (Adaptive Equalization) ----
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
clahe_img = clahe.apply(img)
cv2.imwrite("images/output_CLAHE.jpg", clahe_img)

# ---- 4. Equalized Histogram ----
plt.figure(figsize=(10,4))
plt.hist(equalized.ravel(), 256, [0,256], color='gray')
plt.title("Equalized Histogram")
plt.savefig("results/hist_after.png")
plt.close()

# ---- 5. Display Results ----
titles = ['Original Image', 'Global Histogram Equalization', 'CLAHE (Adaptive)']
images = [img, equalized, clahe_img]

plt.figure(figsize=(14,5))
for i in range(3):
    plt.subplot(1,3,i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()

print("✅ Processing complete! Check 'images/' and 'results/' folders for outputs.")
