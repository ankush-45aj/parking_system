import cv2
import threading


class CameraStream:
    def __init__(self, source):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

        self.is_live = isinstance(source, str) and source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
        self.ret, self.frame = self.cap.read()
        self.stopped = False

        if self.is_live:
            self.thread = threading.Thread(target=self._update, daemon=True)
            self.thread.start()

    def _update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                break
            ret, frame = self.cap.read()
            self.ret, self.frame = ret, frame
            if not ret:
                break

    def read(self):
        if self.is_live:
            return self.ret, self.frame.copy() if self.frame is not None else None
        return self.cap.read()

    def release(self):
        self.stopped = True
        self.cap.release()