# Real-Time Object Detection a

## Project Overview

This project is a **real-time computer vision application** built using **Python, Streamlit, OpenCV, and YOLOv8**.
The system captures live video from a webcam, performs object detection using the YOLOv8 deep learning model, 
and counts the number of people detected in real time.
The application provides a simple web-based interface where users can start the webcam,
view live object detection results, and monitor the total number of people detected on screen.
This project demonstrates how Artificial Intelligence and Computer Vision can be used for real-time object tracking and counting applications.

---

## Features

* Real-time webcam video capture
* Object detection using **YOLOv8**
* Detect multiple objects in live video feed
* Count number of people detected in real time
* Display live annotated video with bounding boxes
* Interactive web interface using **Streamlit**
* Automatic model loading with caching for faster performance

---

## Technologies Used

* Python
* Streamlit
* OpenCV
* YOLOv8
* Ultralytics
* Computer Vision
* Deep Learning

---

## How the System Works

The application follows these steps:

1. Open webcam using OpenCV
2. Capture live video frames
3. Load pre-trained **YOLOv8 Nano model** (`yolov8n.pt`)
4. Detect objects in each frame
5. Check detected class IDs
6. Count objects classified as **Person**
7. Draw bounding boxes around detected objects
8. Display live video feed in Streamlit
9. Update live people counter continuously

---


## Installation

Clone the repository:

```bash
git clone <your-repository-link>
cd project
```

Create virtual environment (optional):

```bash
python -m venv venv
```

Activate environment:

Windows

```bash
venv\Scripts\activate
```

Install required libraries:

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install streamlit opencv-python ultralytics
```

---

## Running the Project

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## Code Workflow

### Load YOLO Model

```python
model = YOLO("yolov8n.pt")
```

### Start Webcam

```python
cap = cv2.VideoCapture(0)
```

### Detect Objects

```python
results = model(frame, stream=True)
```

### Count People

The system checks the object class ID.

```python
cls_id = int(box.cls[0])

if cls_id == 0:
    person_count += 1
```

Class ID **0** in the COCO dataset represents **Person**.

### Display Results

The detected objects are highlighted with bounding boxes and displayed in Streamlit.

```python
annotated_frame = r.plot()
```

---

## Example Output

The system displays:

* Live webcam feed
* Bounding boxes around detected objects
* Real-time people count

Example:

```text
People Counted: 3
```

Objects detected:

* Person
* Chair
* Laptop
* Bottle
* Mobile Phone

---

## Applications

This project can be used in:

* Crowd Monitoring Systems
* Smart Surveillance Systems
* Attendance Monitoring
* Security Systems
* Retail Customer Counting
* Smart City Monitoring
* Traffic Monitoring
* AI-powered CCTV Systems

---

## Future Improvements

Possible improvements include:

* Tracking individual object IDs
* Save detection history to database
* Count vehicles in traffic monitoring
* Add face recognition system
* Multi-camera support
* Upload video file detection
* Detect custom-trained objects

---

## Learning Outcome

This project helps understand:

* Computer Vision fundamentals
* Object Detection using YOLOv8
* Real-time video processing
* Deep Learning model integration
* Webcam frame processing with OpenCV
* Building AI applications using Streamlit

---

## Conclusion

This project successfully implements a real-time object detection and people counting system using YOLOv8.
By combining deep learning with computer vision, the application can detect objects from a live webcam feed and count the number of people present in real time.
It demonstrates how AI can be integrated into practical real-world applications such as surveillance, monitoring, and automated counting systems.
