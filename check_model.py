import cv2
from ultralytics import YOLO

model = YOLO("models/best.pt")
print("MODEL CLASS NAMES:", model.names)

cap = cv2.VideoCapture("data/test_video.mp4")
ret, frame = cap.read()
cap.release()

if not ret:
    print("ERROR: Could not read video frame!")
else:
    results = model(frame, conf=0.05, verbose=False)[0]
    print(f"Total detections at conf=0.05: {len(results.boxes)}")
    for box in results.boxes[:15]:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        print(f"  -> class_id={cls_id} ({model.names[cls_id]}), conf={conf:.2f}")