import cv2
import json
import numpy as np

VIDEO_PATH = "data/test_video.mp4"
OUTPUT_JSON = "data/slots.json"

slots = []
current_points = []


def mouse_callback(event, x, y, flags, param):
    global current_points, slots
    if event == cv2.EVENT_LBUTTONDOWN:
        current_points.append([x, y])
        if len(current_points) == 4:
            slots.append(current_points.copy())
            print(f"Saved slot #{len(slots)}: {current_points}")
            current_points.clear()
    elif event == cv2.EVENT_RBUTTONDOWN:
        # Right-click removes the last point or last completed slot
        if current_points:
            current_points.pop()
        elif slots:
            removed = slots.pop()
            print(f"Removed last slot: {removed}")


cap = cv2.VideoCapture(VIDEO_PATH)
ret, first_frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError(f"Could not read first frame from {VIDEO_PATH}")

cv2.namedWindow("Pick Parking Slots")
cv2.setMouseCallback("Pick Parking Slots", mouse_callback)

print("Instructions:")
print("  - Left-click 4 corners of each parking bay (clockwise or counter-clockwise).")
print("  - Right-click to undo the last point or slot.")
print("  - Press 's' to save to data/slots.json and exit.")
print("  - Press 'q' to quit without saving.")

while True:
    display = first_frame.copy()

    # Draw saved slots in green
    for idx, poly in enumerate(slots):
        pts = np.array(poly, dtype=np.int32)
        cv2.polylines(display, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(display, str(idx + 1), (cx - 8, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

    # Draw in-progress points in yellow
    for p in current_points:
        cv2.circle(display, tuple(p), 5, (0, 255, 255), -1)

    cv2.imshow("Pick Parking Slots", display)
    key = cv2.waitKey(20) & 0xFF

    if key == ord("s"):
        with open(OUTPUT_JSON, "w") as f:
            json.dump(slots, f, indent=2)
        print(f"Saved {len(slots)} slots to {OUTPUT_JSON}")
        break
    elif key == ord("q"):
        print("Exited without saving.")
        break

cv2.destroyAllWindows()