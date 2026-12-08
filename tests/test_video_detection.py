"""
Integration Tests for VeriFrame Multi-Frame Video Detection
===========================================================
Tests:
1. Real video detection via POST /api/detect/video (unseen actor 150.mp4 & 045.mp4)
2. Deepfake video detection via POST /api/detect/video (unseen actor Deepfake)
3. Temporal frame timeline, Grad-CAM, FFT, and DWT payload validation
4. Invalid format (415) and empty file (400) rejection
5. Authenticated MongoDB history logging (media_type == "video")
"""

import time
import unittest
from pathlib import Path

import requests

BASE_URL = "http://127.0.0.1:8000"
REAL_VIDEO_150 = Path("data/raw/faceforensics_c23/original/150.mp4")
FAKE_VIDEO_150 = next(Path("data/raw/faceforensics_c23/Deepfakes").glob("150_*.mp4"), None)
SCREENSHOT_VIDEO = Path("data/raw/faceforensics_c23/original/045.mp4")


class TestVideoDetectionPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = requests.get(f"{BASE_URL}/api/health", timeout=5)
        assert r.status_code == 200, "Backend server is not running!"

        cls.session = requests.Session()
        ts = int(time.time())
        signup_payload = {
            "full_name": "Video Tester",
            "email": f"videotest_{ts}@veriframe.io",
            "username": f"videotest_{ts % 100000}",
            "password": "Password123!",
            "confirm_password": "Password123!",
        }
        cls.session.post(f"{BASE_URL}/api/auth/signup", json=signup_payload, timeout=5)
        login_res = cls.session.post(
            f"{BASE_URL}/api/auth/login",
            json={"identifier": signup_payload["email"], "password": signup_payload["password"]},
            timeout=5,
        )
        assert login_res.status_code == 200, f"Login failed: {login_res.text}"

    def _assert_valid_video_response(self, data: dict):
        self.assertTrue(data["model_ready"])
        self.assertEqual(data["status"], "completed")
        self.assertIn(data["prediction"], ["REAL", "DEEPFAKE"])
        self.assertAlmostEqual(data["real_prob"] + data["deepfake_prob"], 1.0, places=3)
        self.assertGreater(len(data["frame_timeline"]), 0)
        self.assertEqual(data["spatial_analysis"]["status"], "active")
        self.assertIsNotNone(data["spatial_analysis"]["heatmap_b64"])
        self.assertIsNotNone(data["spatial_analysis"]["overlay_b64"])
        self.assertEqual(data["frequency_analysis"]["status"], "active")
        self.assertEqual(data["dwt_analysis"]["status"], "active")
        self.assertIsNotNone(data["history_id"])

    def test_01_real_video_detection_and_history(self):
        target = REAL_VIDEO_150 if REAL_VIDEO_150.exists() else SCREENSHOT_VIDEO
        self.assertTrue(target.exists(), f"Sample video not found: {target}")
        with open(target, "rb") as f:
            res = self.session.post(
                f"{BASE_URL}/api/detect/video",
                files={"file": (target.name, f, "video/mp4")},
                timeout=60,
            )
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self._assert_valid_video_response(data)

        # Verify MongoDB history entry recorded with media_type="video"
        hist_res = self.session.get(f"{BASE_URL}/api/history?media_type=video", timeout=5)
        self.assertEqual(hist_res.status_code, 200)
        items = hist_res.json().get("items", [])
        self.assertTrue(any(it["id"] == data["history_id"] and it["media_type"] == "video" for it in items))

    def test_02_fake_video_detection(self):
        self.assertIsNotNone(FAKE_VIDEO_150)
        with open(FAKE_VIDEO_150, "rb") as f:
            res = self.session.post(
                f"{BASE_URL}/api/detect/video",
                files={"file": (FAKE_VIDEO_150.name, f, "video/mp4")},
                timeout=60,
            )
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self._assert_valid_video_response(data)

    def test_03_screenshot_video_045(self):
        if not SCREENSHOT_VIDEO.exists():
            self.skipTest("045.mp4 not present")
        with open(SCREENSHOT_VIDEO, "rb") as f:
            res = self.session.post(
                f"{BASE_URL}/api/detect/video",
                files={"file": ("045.mp4", f, "video/mp4")},
                timeout=60,
            )
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self._assert_valid_video_response(data)
        print(f"045.mp4 -> {data['prediction']} (conf={data['confidence']:.3f}, fake_prob={data['deepfake_prob']:.3f}, faces={data['video_metadata']['faces_detected']}/{data['video_metadata']['frames_sampled']})")

    def test_04_invalid_file_type_and_empty(self):
        r1 = self.session.post(
            f"{BASE_URL}/api/detect/video",
            files={"file": ("notes.txt", b"not a video", "text/plain")},
            timeout=10,
        )
        self.assertEqual(r1.status_code, 415)

        r2 = self.session.post(
            f"{BASE_URL}/api/detect/video",
            files={"file": ("empty.mp4", b"", "video/mp4")},
            timeout=10,
        )
        self.assertEqual(r2.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
