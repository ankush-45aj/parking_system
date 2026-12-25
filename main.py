import cv2
from camera_stream import CameraStream
from detector import ParkingDetector

# --- CONFIGURATION ---
MODEL_PATH = "yolov8n.pt"
CONFIDENCE = 0.25
SLOTS_PATH = "data/slots.json"

# Test video (use now)
VIDEO_SOURCE = "data/test_video.mp4"

# Real CCTV stream (uncomment and edit when ready)
# VIDEO_SOURCE = "rtsp://username:password@192.168.1.100:554/stream"

# Run inference every Nth frame to keep FPS smooth on CPU (1 = every frame)
PROCESS_EVERY_N_FRAMES = 1


def main():
    detector = ParkingDetector(model_path=MODEL_PATH, slots_path=SLOTS_PATH, conf=CONFIDENCE)
    stream = CameraStream(VIDEO_SOURCE)

    frame_idx = 0
    last_annotated = None

    try:
        while True:
            ret, frame = stream.read()
            if not ret or frame is None:
                print("End of stream or failed to read frame.")
                break

            frame_idx += 1
            if frame_idx % PROCESS_EVERY_N_FRAMES == 0 or last_annotated is None:
                annotated, empty_count, car_count = detector.process_frame(frame)
                last_annotated = annotated
                print(f"Frame {frame_idx} -> Empty: {empty_count} | Cars: {car_count}")

            cv2.imshow("Real-Time Parking Detection", last_annotated)

            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stream.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()