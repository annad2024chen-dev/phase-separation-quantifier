import cv2
import numpy as np
from skimage import exposure

def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    background = cv2.medianBlur(blur, 25)
    corrected = cv2.subtract(blur, background)
    enhanced = exposure.equalize_adapthist(corrected)
    return (enhanced * 255).astype(np.uint8)
