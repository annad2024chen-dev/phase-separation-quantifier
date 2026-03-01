import numpy as np

def extract_features(droplets, image):

    areas = []
    contrasts = []
    intensities = []

    for d in droplets:

        A = d.area
        I = d.mean_intensity

        minr, minc, maxr, maxc = d.bbox
        bg_region = image[minr:maxr, minc:maxc]
        I_bg = np.mean(bg_region)

        C = I / (I_bg + 1e-6)

        areas.append(A)
        contrasts.append(C)
        intensities.append(I)

    # ====== 新增统计 ======
    droplet_count = len(areas)

    if droplet_count > 0:
        mean_area = float(np.mean(areas))
        mean_contrast = float(np.mean(contrasts))
    else:
        mean_area = 0
        mean_contrast = 0

    return {
        "droplet_count": droplet_count,
        "mean_area": mean_area,
        "mean_contrast": mean_contrast,
        "areas": areas,
        "contrasts": contrasts,
        "intensities": intensities
    }
