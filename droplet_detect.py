import numpy as np
import cv2
from skimage.measure import label, regionprops

def detect_droplets(image):
    image = np.array(image, dtype=np.uint8)
    mean = np.mean(image)
    std = np.std(image)
    threshold = np.percentile(image[image > 0], 90)
    print("Threshold:", threshold)

    _, binary = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
    print("Binary sum:", np.sum(binary))
    labeled = label(binary)
    regions = regionprops(labeled, intensity_image=image)
    print("Number of regions:", len(regions))

    droplets = []
    for r in regions:
        if r.area > 2:
            droplets.append(r)

    # ==============================
    # 新增定量指标计算
    # ==============================

       # ==============================
    # 新增定量指标计算（科学修正版）
    # ==============================

    # 细胞真实面积（只算ROI内）
    cell_area = np.count_nonzero(image > 0)

    droplet_area = sum([r.area for r in droplets])

    AF = droplet_area / cell_area if cell_area > 0 else 0

    if droplet_area > 0:

        droplet_mask = (binary > 0)
        cytosol_mask = (binary == 0) & (image > 0)

        if np.any(cytosol_mask):

            mean_droplet = np.mean(image[droplet_mask])
            mean_cytosol = np.mean(image[cytosol_mask])

            PC = mean_droplet / mean_cytosol if mean_cytosol > 0 else 1

        else:
            PC = 1

    else:
        PC = 1

    valid_pixels = image[image > 0]

    if len(valid_pixels) > 0:
        global_mean = np.mean(valid_pixels)
        global_var = np.var(valid_pixels)
        CV2 = global_var / (global_mean ** 2) if global_mean > 0 else 0
    else:
        CV2 = 0

    PSI = AF * (PC - 1)

    return droplets, binary, AF, PC, CV2, PSI
