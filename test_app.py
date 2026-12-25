import os
import tempfile
import unittest
from unittest.mock import patch

from app import ParkingService, create_app


class ParkingApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        service = ParkingService(self.temporary_directory.name, "unused-model.pt")
        self.app = create_app(service, start_worker=False)
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()
        self.api_key = "test-camera-key"
        self.headers = {"Authorization": f"Bearer {self.api_key}"}
        self.api_key_environment = patch.dict(os.environ, {"CAMERA_API_KEY": self.api_key})
        self.api_key_environment.start()
        self.addCleanup(self.api_key_environment.stop)
        self.addCleanup(self.temporary_directory.cleanup)

    def test_api_key_required_for_configuration(self):
        response = self.client.post(
            "/api/cameras/lot-a",
            json={"source": "rtsp://camera.example/stream"},
        )
        self.assertEqual(response.status_code, 401)

    def test_rejects_negative_device_index(self):
        response = self.client.post(
            "/api/cameras/lot-a",
            json={"source": -1},
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 400)

    def test_slots_persist_per_camera(self):
        with patch.object(self.app.config["PARKING_SERVICE"], "activate"):
            configured = self.client.post(
                "/api/cameras/lot-a",
                json={"source": "rtsp://camera.example/stream"},
                headers=self.headers,
            )
            self.assertEqual(configured.status_code, 200)

            slots = [[[10, 20], [100, 20], [100, 80], [10, 80]]]
            saved = self.client.put(
                "/api/cameras/lot-a/slots",
                json={"slots": slots},
                headers=self.headers,
            )
            self.assertEqual(saved.status_code, 200)

        restored_service = ParkingService(
            self.temporary_directory.name, "unused-model.pt"
        )
        restored_app = create_app(restored_service, start_worker=False)
        restored = restored_app.test_client().get(
            "/api/cameras/lot-a/slots", headers=self.headers
        )
        self.assertEqual(restored.status_code, 200)
        self.assertEqual(restored.get_json()["slots"], slots)

    def test_rejects_slots_with_non_quadrilateral_points(self):
        with patch.object(self.app.config["PARKING_SERVICE"], "activate"):
            self.client.post(
                "/api/cameras/lot-a",
                json={"source": "test_video.mp4"},
                headers=self.headers,
            )
            response = self.client.put(
                "/api/cameras/lot-a/slots",
                json={"slots": [[[1, 2], [3, 4], [5, 6]]]},
                headers=self.headers,
            )
        self.assertEqual(response.status_code, 400)

    def test_results_do_not_expose_camera_source(self):
        with patch.object(self.app.config["PARKING_SERVICE"], "activate"):
            self.client.post(
                "/api/cameras/lot-a",
                json={"source": "rtsp://user:secret@camera.example/stream"},
                headers=self.headers,
            )
        response = self.client.get("/api/cameras/lot-a/results")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("secret", response.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
