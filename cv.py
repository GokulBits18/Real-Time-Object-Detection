import random
import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="YOLO Live Advanced Analytics", layout="centered"
)
st.title("📏 Advanced Object Tracker & Distance Analyzer")
st.write(
    "This system tracks multi-object categories with persistent distinct colors, "
    "calculates physical depth, and streams live distance data to your dashboard."
)

# --- SPATIAL DEPTH CALIBRATION ---
# Default reference heights in centimeters for common objects
OBJECT_HEIGHTS = {
    "Person": 165.0,
    "Cup": 12.0,
    "Bottle": 25.0,
    "Laptop": 22.0,
    "Mouse": 4.0,
    "Cell Phone": 15.0,
}
DEFAULT_HEIGHT = 20.0  # Fallback size for any unlisted object
FOCAL_LENGTH = 700.0  # Camera focal calibration constant
CONFIDENCE_THRESHOLD = 0.25


@st.cache_resource
def load_yolo():
    return YOLO("yolov8n.pt")


model = load_yolo()
class_names = model.names

# --- SESSION STATE REGISTER STORAGE ---
if "historical_tracks" not in st.session_state:
    st.session_state.historical_tracks = {}

# Dynamic color generation repository per class category
if "category_colors" not in st.session_state:
    st.session_state.category_colors = {}

run_webcam = st.sidebar.checkbox("Start Webcam", value=False)
frame_placeholder = st.empty()
metrics_dashboard_placeholder = st.empty()

if run_webcam:
    cap = cv2.VideoCapture(0)

    while cap.isOpened() and run_webcam:
        ret, frame = cap.read()
        if not ret:
            st.sidebar.error("Failed to grab frame.")
            break

        # Run tracking pipeline
        results = model.track(
            source=frame,
            persist=True,
            conf=CONFIDENCE_THRESHOLD,
            tracker="botsort.yaml",
            verbose=False,
        )

        active_frame_counts = {}
        live_distances = (
            {}
        )  # Stores the closest distance for each active category

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            track_ids = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else None
            )
            class_ids = (
                boxes.cls.int().cpu().tolist()
                if boxes.cls is not None
                else []
            )
            xyxy_list = boxes.xyxy.cpu().tolist()

            for i in range(len(class_ids)):
                cls_id = class_ids[i]
                object_name = class_names[cls_id].title()

                # --- 1. PERSISTENT CATEGORY COLOR LOGIC ---
                if object_name not in st.session_state.category_colors:
                    # Generate a permanent random color (BGR) for this object type
                    st.session_state.category_colors[object_name] = (
                        random.randint(0, 255),
                        random.randint(0, 255),
                        random.randint(0, 255),
                    )
                box_color = st.session_state.category_colors[object_name]

                # --- 2. TRIANGLE SIMILARITY DISTANCE CALCULATION ---
                x1, y1, x2, y2 = map(int, xyxy_list[i])
                pixel_height = y2 - y1

                if pixel_height > 0:
                    real_h = OBJECT_HEIGHTS.get(object_name, DEFAULT_HEIGHT)
                    distance_m = (real_h * FOCAL_LENGTH) / (
                        pixel_height * 100.0
                    )
                else:
                    distance_m = 0.0

                # Track closest visible distance per object class for the UI dashboard
                if distance_m > 0:
                    if (
                        object_name not in live_distances
                        or distance_m < live_distances[object_name]
                    ):
                        live_distances[object_name] = distance_m

                # --- 3. CORE TELEMETRY TRACK REGISTRY ---
                if track_ids is not None and i < len(track_ids):
                    track_id = track_ids[i]
                    active_frame_counts[object_name] = (
                        active_frame_counts.get(object_name, 0) + 1
                    )

                    if object_name not in st.session_state.historical_tracks:
                        st.session_state.historical_tracks[object_name] = set()
                    st.session_state.historical_tracks[object_name].add(
                        track_id
                    )
                    id_string = f"ID: {track_id} | "
                else:
                    id_string = ""

                # --- 4. VIDEO CANVAS RENDERING ---
                # Draw object bounding box using its unique category color
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                # Draw the Tracking ID & Name label in the unique category color
                label_text = f"{id_string}{object_name}"
                cv2.putText(
                    frame,
                    label_text,
                    (x1, y1 - 25 if y1 - 25 > 10 else y1 + 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    box_color,
                    2,
                )

                # Draw the Distance reading explicitly in RED (BGR: 0, 0, 255)
                distance_text = f"Dist: {distance_m:.2f}m"
                cv2.putText(
                    frame,
                    distance_text,
                    (x1, y1 - 8 if y1 - 8 > 10 else y1 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2,
                )

            annotated_frame = frame
        else:
            annotated_frame = frame

        rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        # --- 5. STREAMLIT METRICS DASHBOARD WITH LIVE DISTANCES ---
        with metrics_dashboard_placeholder.container():
            all_categories = set(active_frame_counts.keys()).union(
                set(st.session_state.historical_tracks.keys())
            )
            if all_categories:
                st.markdown("### 📊 Live Tracking Analytics")
                for obj in sorted(all_categories):
                    current_active = active_frame_counts.get(obj, 0)
                    total_unique = len(
                        st.session_state.historical_tracks.get(obj, set())
                    )
                    dist_val = live_distances.get(obj, 0.0)
                    dist_display = f"{dist_val:.2f} m" if dist_val > 0 else "N/A"

                    # Structure data into columns
                    col_label, col_live, col_total, col_dist = st.columns(
                        [2, 2, 2, 2]
                    )
                    col_label.markdown(f"**{obj}**")
                    col_live.metric(label="In Frame", value=current_active)
                    col_total.metric(label="Total Unique", value=total_unique)
                    col_dist.metric(label="Live Distance", value=dist_display)
                    st.markdown("---")
            else:
                st.markdown("### 🔍 Looking for objects...")

        frame_placeholder.image(
            rgb_frame, channels="RGB", use_container_width=True
        )

    cap.release()
    frame_placeholder.empty()
    metrics_dashboard_placeholder.empty()
else:
    st.session_state.historical_tracks.clear()
    st.info("Check the 'Start Webcam' box in the sidebar to begin.")