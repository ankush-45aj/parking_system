import hmac
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import cv2
from flask import Flask, abort, jsonify, request, send_file

from camera_stream import CameraStream
from detector import ParkingDetector


LOGGER = logging.getLogger(__name__)
CAMERA_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_SLOTS = 500
MAX_COORDINATE = 10000


class ParkingService:
    def __init__(self, data_dir, model_path, confidence=0.25):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = model_path
        self.confidence = confidence
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._active_camera = self._read_active_camera()
        self._revision = 0
        self._results = {}
        self._snapshots = {}
        self._thread = None

    def _camera_file(self, camera_id):
        return self.data_dir / (camera_id + ".json")

    def _read_active_camera(self):
        path = self.data_dir / "active_camera.json"
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as file:
            camera_id = json.load(file).get("camera_id")
        if camera_id is not None and not CAMERA_ID_PATTERN.fullmatch(camera_id):
            raise ValueError("Invalid active camera ID in persisted configuration")
        return camera_id

    def _load_camera(self, camera_id):
        path = self._camera_file(camera_id)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def _write_json(self, path, value):
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(value, file, indent=2)
            file.flush()
            os.fsync(file.fileno())
        temporary_path.replace(path)

    def configure_camera(self, camera_id, source):
        with self._lock:
            config = self._load_camera(camera_id) or {"slots": []}
            config["source"] = source
            self._write_json(self._camera_file(camera_id), config)
        self.activate(camera_id)

    def configure_slots(self, camera_id, slots):
        with self._lock:
            config = self._load_camera(camera_id)
            if config is None:
                return False
            config["slots"] = slots
            self._write_json(self._camera_file(camera_id), config)
        self.activate(camera_id)
        return True

    def get_slots(self, camera_id):
        with self._lock:
            config = self._load_camera(camera_id)
            return None if config is None else config.get("slots", [])

    def activate(self, camera_id):
        with self._lock:
            self._active_camera = camera_id
            self._revision += 1
            self._write_json(
                self.data_dir / "active_camera.json", {"camera_id": camera_id}
            )
            self._results[camera_id] = self._new_result(camera_id, "connecting")
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run, name="parking-camera-worker", daemon=True
                )
                self._thread.start()
            self._wake.set()

    def start(self):
        if self._active_camera is not None:
            self.activate(self._active_camera)

    @staticmethod
    def _new_result(camera_id, status):
        return {
            "camera_id": camera_id,
            "status": status,
            "empty_slots": 0,
            "occupied_slots": 0,
            "total_slots": 0,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def get_result(self, camera_id):
        with self._lock:
            current = self._results.get(camera_id)
            if current is not None:
                return dict(current)
            config = self._load_camera(camera_id)
            status = "configured" if config is not None else "not_configured"
            result = self._new_result(camera_id, status)
            if config is not None:
                result["total_slots"] = len(config.get("slots", []))
            return result

    def get_snapshot(self, camera_id):
        with self._lock:
            return self._snapshots.get(camera_id)

    def _set_result(self, camera_id, status, empty=0, occupied=0, total=0):
        with self._lock:
            self._results[camera_id] = {
                "camera_id": camera_id,
                "status": status,
                "empty_slots": empty,
                "occupied_slots": occupied,
                "total_slots": total,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }

    def _set_snapshot(self, camera_id, frame):
        height, width = frame.shape[:2]
        encoded, buffer = cv2.imencode(".jpg", frame)
        if encoded:
            with self._lock:
                self._snapshots[camera_id] = (buffer.tobytes(), width, height)

    def _run(self):
        camera_id = None
        revision = -1
        stream = None
        detector = None
        retry_after = 0

        while True:
            self._wake.wait(timeout=0.25 if stream is None else 0.01)
            self._wake.clear()

            with self._lock:
                active_camera = self._active_camera
                current_revision = self._revision
                config = self._load_camera(active_camera) if active_camera else None

            if active_camera != camera_id or current_revision != revision:
                if stream is not None:
                    stream.release()
                stream = None
                detector = None
                camera_id = active_camera
                revision = current_revision
                retry_after = 0

            if camera_id is None or config is None or "source" not in config:
                continue
            if stream is None and time.monotonic() >= retry_after:
                new_stream = None
                try:
                    new_stream = CameraStream(config["source"])
                    slots = config.get("slots", [])
                    new_detector = (
                        ParkingDetector(
                            model_path=self.model_path,
                            conf=self.confidence,
                            slots=slots,
                        )
                        if slots
                        else None
                    )
                    stream = new_stream
                    detector = new_detector
                except (RuntimeError, OSError, cv2.error, ValueError) as error:
                    if new_stream is not None:
                        new_stream.release()
                    LOGGER.error(
                        "Camera setup failed for %s (%s)",
                        camera_id,
                        type(error).__name__,
                    )
                    self._set_result(camera_id, "error")
                    retry_after = time.monotonic() + 3
                    continue

            if stream is None:
                continue

            ret, frame = stream.read()
            if not ret or frame is None:
                stream.release()
                stream = None
                detector = None
                self._set_result(camera_id, "waiting_for_camera")
                retry_after = time.monotonic() + 3
                continue

            if detector is None:
                self._set_snapshot(camera_id, frame)
                self._set_result(camera_id, "needs_slots")
                continue

            try:
                annotated, empty_count, occupied_count = detector.process_frame(frame)
                self._set_snapshot(camera_id, annotated)
                self._set_result(
                    camera_id,
                    "running",
                    empty=empty_count,
                    occupied=occupied_count,
                    total=empty_count + occupied_count,
                )
            except (RuntimeError, OSError, cv2.error, ValueError) as error:
                LOGGER.error(
                    "Detection failed for %s (%s)",
                    camera_id,
                    type(error).__name__,
                )
                stream.release()
                stream = None
                detector = None
                self._set_result(camera_id, "error")
                retry_after = time.monotonic() + 3


def _validate_camera_id(camera_id):
    if not CAMERA_ID_PATTERN.fullmatch(camera_id):
        abort(400, description="camera_id must use 1-64 letters, numbers, '_' or '-'.")


def _require_api_key():
    expected = os.environ.get("CAMERA_API_KEY")
    if not expected:
        abort(503, description="Camera API writes are disabled until CAMERA_API_KEY is set.")
    supplied = request.headers.get("Authorization", "")
    if not supplied.startswith("Bearer ") or not hmac.compare_digest(
        supplied[7:], expected
    ):
        abort(401, description="A valid Bearer token is required.")


def _validate_source(source):
    if isinstance(source, bool) or not isinstance(source, (str, int)):
        abort(
            400,
            description="source must be a stream URL, video path, or integer device index.",
        )
    if isinstance(source, int) and source < 0:
        abort(400, description="Integer camera device indexes must be zero or greater.")
    if isinstance(source, str):
        source = source.strip()
        if not source or len(source) > 2048:
            abort(400, description="source must contain 1-2048 characters.")
    return source


def _validate_slots(body):
    if not isinstance(body, dict) or not isinstance(body.get("slots"), list):
        abort(400, description='JSON body must contain a "slots" array.')
    slots = body["slots"]
    if not 1 <= len(slots) <= MAX_SLOTS:
        abort(400, description=f"slots must contain between 1 and {MAX_SLOTS} polygons.")
    for polygon in slots:
        if not isinstance(polygon, list) or len(polygon) != 4:
            abort(400, description="Each parking slot must have exactly four [x, y] points.")
        for point in polygon:
            if (
                not isinstance(point, list)
                or len(point) != 2
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 0 <= value <= MAX_COORDINATE
                    for value in point
                )
            ):
                abort(
                    400,
                    description=f"Each point must contain integer x/y coordinates from 0 to {MAX_COORDINATE}.",
                )
    return slots


def create_app(service=None, start_worker=True):
    if service is None:
        data_dir = os.environ.get("PARKING_DATA_DIR", "data/cameras")
        model_path = os.environ.get("PARKING_MODEL_PATH", "yolov8n.pt")
        service = ParkingService(data_dir, model_path)

    app = Flask(__name__)
    app.config["PARKING_SERVICE"] = service
    if start_worker:
        service.start()

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/api/cameras/<camera_id>")
    def configure_camera(camera_id):
        _require_api_key()
        _validate_camera_id(camera_id)
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "source" not in body:
            abort(400, description='JSON body must contain a "source".')
        service.configure_camera(camera_id, _validate_source(body["source"]))
        return jsonify({"camera_id": camera_id, "status": "configured"}), 200

    @app.get("/api/cameras/<camera_id>/slots")
    def get_slots(camera_id):
        _require_api_key()
        _validate_camera_id(camera_id)
        slots = service.get_slots(camera_id)
        if slots is None:
            abort(404, description="Camera is not configured.")
        return jsonify({"camera_id": camera_id, "slots": slots})

    @app.put("/api/cameras/<camera_id>/slots")
    def configure_slots(camera_id):
        _require_api_key()
        _validate_camera_id(camera_id)
        slots = _validate_slots(request.get_json(silent=True))
        if not service.configure_slots(camera_id, slots):
            abort(404, description="Configure the camera source before saving slots.")
        return jsonify(
            {"camera_id": camera_id, "status": "saved", "total_slots": len(slots)}
        )

    @app.get("/api/cameras/<camera_id>/snapshot")
    def get_snapshot(camera_id):
        _require_api_key()
        _validate_camera_id(camera_id)
        snapshot = service.get_snapshot(camera_id)
        if snapshot is None:
            abort(404, description="No camera frame is available yet.")
        image, width, height = snapshot
        response = send_file(BytesIO(image), mimetype="image/jpeg")
        response.headers["X-Frame-Width"] = str(width)
        response.headers["X-Frame-Height"] = str(height)
        return response

    @app.get("/api/cameras/<camera_id>/results")
    def get_results(camera_id):
        _validate_camera_id(camera_id)
        return jsonify(service.get_result(camera_id))

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "10000")))
