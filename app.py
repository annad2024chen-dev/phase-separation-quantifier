import streamlit as st
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from PIL import Image

from image_preprocess import preprocess
from droplet_detect import detect_droplets
from feature_extract import extract_features
from visualize import overlay_droplets

from streamlit_drawable_canvas import st_canvas

# -----------------------------
# 页面设置
# -----------------------------
st.set_page_config(page_title="Phase Separation Quantifier 1.4")
st.title("Phase Separation Quantifier 1.4")

HISTORY_CSV = "results_history.csv"

uploaded = st.file_uploader("Upload confocal image", type=["png", "jpg", "tif"])

if uploaded:

    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    if image is None:
        st.error("Image loading failed.")
        st.stop()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img_height, img_width = image.shape[:2]

    st.subheader("Step 1: Click to create polygon ROI (Optional)")
    st.markdown("Click multiple points to create a polygon. Double-click to close shape.")

    canvas_result = st_canvas(
        fill_color="rgba(0,0,0,0)",
        stroke_width=2,
        stroke_color="#FF0000",
        background_image=Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
        update_streamlit=True,
        height=img_height,
        width=img_width,
        drawing_mode="polygon",
        key="canvas",
    )

    confirm = st.button("Confirm ROI and Run Analysis")

    if confirm:

        # 默认 ROI = 全图
        roi_mask = np.ones((img_height, img_width), dtype=np.uint8)
        pts = None

        # -----------------------------
        # 解析 polygon ROI
        # -----------------------------
        if canvas_result.json_data is not None:

            objects = canvas_result.json_data.get("objects", [])

            if len(objects) > 0:

                obj = objects[0]
                path = obj.get("path", [])

                points = []

                for p in path:
                    if isinstance(p, (list, tuple)):
                        numeric = [c for c in p if isinstance(c, (int, float))]
                        if len(numeric) >= 2:
                            points.append((int(numeric[0]), int(numeric[1])))

                if len(points) >= 3:
                    pts = np.array(points, np.int32).reshape((-1, 1, 2))
                    roi_mask = np.zeros((img_height, img_width), dtype=np.uint8)
                    cv2.fillPoly(roi_mask, [pts], 1)
                else:
                    st.warning("Invalid ROI. Using full image.")

        # -----------------------------
        # 生成 ROI 图像
        # -----------------------------
        roi_image = gray.copy()

        if roi_mask is not None:
            roi_image = roi_image * roi_mask

        # 强制转换类型（关键）
        roi_image = np.array(roi_image, dtype=np.uint8)

        # 防止空 ROI 崩溃
        if np.sum(roi_image) == 0:
            st.error("ROI contains no signal.")
            st.stop()

        # -----------------------------
        # 液滴检测 + 指标计算
        # -----------------------------
        droplets, binary, AF, PC, CV2, PSI = detect_droplets(roi_image)

        # -----------------------------
        # 特征提取
        # -----------------------------
        features = extract_features(droplets, roi_image)

        droplet_count = features.get("droplet_count", 0)
        mean_area = features.get("mean_area", 0)
        mean_contrast = features.get("mean_contrast", 0)

        # -----------------------------
        # 可视化
        # -----------------------------
        overlay = overlay_droplets(image.copy(), droplets)

        if pts is not None:
            cv2.polylines(overlay, [pts], True, (0, 0, 255), 2)

        st.image(overlay, caption="Detected droplets with ROI")

        # -----------------------------
        # 输出结果
        # -----------------------------
        st.subheader("Metrics")

        metrics_row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image_name": uploaded.name,
            "droplet_count": droplet_count,
            "mean_area": mean_area,
            "mean_contrast": mean_contrast,
            "AF": float(AF),
            "PC": float(PC),
            "CV2": float(CV2),
            "PSI": float(PSI)
        }

        st.write(metrics_row)

        try:
            df_history = pd.read_csv(HISTORY_CSV)
            df_history = pd.concat([df_history, pd.DataFrame([metrics_row])], ignore_index=True)
        except FileNotFoundError:
            df_history = pd.DataFrame([metrics_row])

        df_history.to_csv(HISTORY_CSV, index=False)

        st.subheader("History")
        st.dataframe(df_history)

    
