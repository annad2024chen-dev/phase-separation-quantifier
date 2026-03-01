import cv2

def overlay_droplets(image, droplets):

    overlay = image.copy()

    for d in droplets:
        minr, minc, maxr, maxc = d.bbox
        cv2.rectangle(overlay, (minc,minr), (maxc,maxr), (0,255,0), 1)

    return overlay
