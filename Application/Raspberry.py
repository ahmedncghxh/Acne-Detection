import cv2
import time
import os
from ultralytics import YOLO

# ============= CONFIGURATION =============
CONFIDENCE_THRESHOLD = 0.05  # Keep as per your original
IOU_THRESHOLD = 0.5
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
USE_PICAMERA = True  # Set False for USB webcam
MODEL_PATH = "/home/mahmed/Documents/Acne-Detection/archive/data-2/detect/weights/best.onnx"
# =========================================

# Initialize model
print("Loading model...")
model = YOLO(MODEL_PATH)
print("Model loaded!")

# Initialize camera
cap = None

# Try Picamera2 first (Raspberry Pi camera)
if USE_PICAMERA:
    try:
        from picamera2 import Picamera2
        cap = Picamera2()
        config = cap.create_preview_configuration(
            main={"size": (FRAME_WIDTH, FRAME_HEIGHT)}
        )
        cap.configure(config)
        cap.start()
        time.sleep(1)  # Allow camera to warm up
        print("PiCamera initialized successfully!")
    except ImportError:
        print("Picamera2 not found, falling back to OpenCV...")
        USE_PICAMERA = False

# Fallback to USB camera
if not USE_PICAMERA:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
    
    if not cap.isOpened():
        print("Camera not found!")
        exit()
    print("USB Camera initialized successfully!")

print("\nPress 'q' to quit")
print("=" * 40)

# FPS counter
fps = 0
frame_count = 0
start_time = time.time()

while True:
    # Capture frame
    if USE_PICAMERA:
        frame = cap.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    else:
        ret, frame = cap.read()
        if not ret:
            break
    
    # Optional: Resize for faster processing
    # Uncomment if you need even faster performance
    # frame = cv2.resize(frame, (320, 240))
    
    # Run inference (same as your original)
    results = model.predict(frame, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD)
    
    # Annotate frame
    annotated = results[0].plot()
    
    # Calculate and display FPS
    frame_count += 1
    if time.time() - start_time >= 1.0:
        fps = frame_count / (time.time() - start_time)
        frame_count = 0
        start_time = time.time()
    
    # Add FPS and info to frame
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Show detection count
    num_detections = len(results[0].boxes)
    cv2.putText(annotated, f"Detections: {num_detections}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    # Display
    cv2.imshow("Acne Detection - Raspberry Pi", annotated)
    
    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
print("\nCleaning up...")
if USE_PICAMERA:
    cap.stop()
else:
    cap.release()
cv2.destroyAllWindows()
print("Done!")