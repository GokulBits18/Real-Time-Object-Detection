import streamlit as st
import cv2
from ultralytics import YOLO

st.set_page_config(page_title="YOLO Live Tracker", layout="centered")
st.title("🚀 Real-Time YOLO Object Tracker & Counter")


@st.cache_resource
def load_yolo():
    return YOLO("yolov8n.pt")

model = load_yolo()

run_webcam = st.sidebar.checkbox("Start Webcam", value=False)
frame_placeholder = st.empty()
counter_placeholder = st.empty()

if run_webcam:
    cap = cv2.VideoCapture(0)
    
    while cap.isOpened() and run_webcam:
        ret, frame = cap.read()
        if not ret:
            st.sidebar.error("Failed to grab frame.")
            break
            
    
        results = model(frame, stream=True)
        
        person_count = 0
        
        for r in results:
        
            for box in r.boxes:
                # Get class ID (e.g., 0 is 'person' in the COCO dataset)
                cls_id = int(box.cls[0])
                if cls_id == 0:
                    person_count += 1
            
            annotated_frame = r.plot()
            
        # Convert BGR to RGB for Streamlit display
        rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
        # Display the live total count and video feed
        counter_placeholder.metric(label="People Counted", value=person_count)
        frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
        
    cap.release()
    frame_placeholder.empty()
    counter_placeholder.empty()
else:
    st.info("Check the 'Start Webcam' box in the sidebar to begin.")