import base64
import unittest

from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.schemas.consensus import (
    ConsensusResult,
    ConsensusStatus,
    VoteCandidate
)

from app.schemas.ocr_result import LiveOCRResult

from app.services.ocr_result_buffer import (
    OCRResultBuffer,
    build_ocr_result,
    encode_crop
)

from app.api.routes.recognition_ocr import router


def make_result(track_id=1, frame_number=1):

    return LiveOCRResult(
        track_id=track_id,
        frame_number=frame_number,
        raw_plate="8กธ4415",
        raw_province="กรุงเทพมหานคร",
        detection_confidence=0.95,
        plate_confidence=0.92,
        province_confidence=0.90,
        sharpness=1200.0,
        ocr_ms=100.0
    )


class TestOCRResultBuffer(unittest.TestCase):

    def setUp(self):

        self.buffer = OCRResultBuffer(max_results=3)
        self.session_id = uuid4()

    def test_initial_state(self):

        self.assertIsNone(
            self.buffer.get_latest(self.session_id)
        )

        self.assertFalse(
            self.buffer.publish(
                self.session_id,
                make_result()
            )
        )

    def test_latest_result_per_track(self):

        self.buffer.begin_session(self.session_id)

        self.buffer.publish(
            self.session_id,
            make_result(1, 5)
        )

        self.buffer.publish(
            self.session_id,
            make_result(2, 6)
        )

        self.buffer.publish(
            self.session_id,
            make_result(1, 10)
        )

        snapshot = self.buffer.get_latest(
            self.session_id
        )

        self.assertEqual(len(snapshot.results), 2)

        self.assertEqual(
            [item.track_id for item in snapshot.results],
            [1, 2]
        )

        self.assertEqual(
            snapshot.results[0].frame_number,
            10
        )

    def test_reject_old_and_duplicate_frames(self):

        self.buffer.begin_session(self.session_id)

        self.assertTrue(
            self.buffer.publish(
                self.session_id,
                make_result(1, 10)
            )
        )

        for frame in (5, 10):

            self.assertFalse(
                self.buffer.publish(
                    self.session_id,
                    make_result(1, frame)
                )
            )

    def test_session_isolation(self):

        self.buffer.begin_session(self.session_id)

        other_id = uuid4()

        self.assertFalse(
            self.buffer.publish(
                other_id,
                make_result()
            )
        )

        self.assertIsNone(
            self.buffer.get_latest(other_id)
        )

        self.assertFalse(
            self.buffer.end_session(other_id)
        )

        self.buffer.begin_session(other_id)

        self.assertIsNone(
            self.buffer.get_latest(self.session_id)
        )

        self.assertEqual(
            self.buffer.get_latest(other_id).results,
            ()
        )

    def test_completed_session_retention(self):

        self.buffer.begin_session(self.session_id)

        self.buffer.publish(
            self.session_id,
            make_result()
        )

        self.assertTrue(
            self.buffer.end_session(self.session_id)
        )

        self.assertEqual(
            len(
                self.buffer.get_latest(
                    self.session_id
                ).results
            ),
            1
        )

        self.assertFalse(
            self.buffer.publish(
                self.session_id,
                make_result(2, 2)
            )
        )

    def test_capacity_limit(self):

        self.buffer.begin_session(self.session_id)

        for index in range(1, 6):

            self.buffer.publish(
                self.session_id,
                make_result(index, index)
            )

        snapshot = self.buffer.get_latest(
            self.session_id
        )

        self.assertEqual(
            [item.track_id for item in snapshot.results],
            [5, 4, 3]
        )

    def test_clear(self):

        self.buffer.begin_session(self.session_id)

        self.buffer.publish(
            self.session_id,
            make_result()
        )

        self.buffer.clear()

        self.assertIsNone(
            self.buffer.get_latest(self.session_id)
        )


class TestOCRResultBuilder(unittest.TestCase):

    def test_skip_missing_ocr(self):

        observation = SimpleNamespace(ocr=None)

        self.assertIsNone(
            build_ocr_result(observation, 1)
        )

    def test_encode_crop(self):

        crop = np.zeros(
            (600, 1200, 3),
            dtype=np.uint8
        )

        encoded, width, height = encode_crop(crop)

        self.assertEqual(width, 480)
        self.assertEqual(height, 240)

        decoded = cv2.imdecode(
            np.frombuffer(
                base64.b64decode(encoded),
                dtype=np.uint8
            ),
            cv2.IMREAD_COLOR
        )

        self.assertEqual(
            decoded.shape[:2],
            (240, 480)
        )

    def test_empty_crop(self):

        encoded, width, height = encode_crop(None)

        self.assertIsNone(encoded)
        self.assertEqual(width, 0)
        self.assertEqual(height, 0)

    def test_confirmed_result(self):

        consensus = ConsensusResult(
            track_id=1,
            status=ConsensusStatus.CONFIRMED,
            plate_candidate=VoteCandidate(
                value="8กธ4415",
                votes=3,
                total_votes=3,
                ratio=1.0,
                is_tied=False,
                is_confirmed=True
            ),
            province_candidate=VoteCandidate(
                value="กรุงเทพมหานคร",
                votes=2,
                total_votes=2,
                ratio=1.0,
                is_tied=False,
                is_confirmed=True
            ),
            total_observations=3,
            reason="consensus_confirmed"
        )

        observation = SimpleNamespace(
            track_id=1,
            track=SimpleNamespace(
                confidence=0.95,
                sharpness=1200.0,
                crop=np.zeros(
                    (60, 120, 3),
                    dtype=np.uint8
                )
            ),
            ocr=SimpleNamespace(
                plate="8กธ4415",
                province="กรุงเทพมหานคร",
                plate_confidence=0.94,
                province_confidence=0.90,
                processing_ms=120.0
            ),
            consensus=consensus,
            recognition=None
        )

        result = build_ocr_result(
            observation,
            10
        )

        self.assertEqual(
            result.consensus_status,
            ConsensusStatus.CONFIRMED
        )

        self.assertEqual(
            result.confirmed_plate,
            "8กธ4415"
        )

        self.assertEqual(
            result.confirmed_province,
            "กรุงเทพมหานคร"
        )

        self.assertEqual(
            result.plate_candidate.votes,
            3
        )

        self.assertIsNotNone(
            result.crop_base64
        )


class TestOCRResultAPI(unittest.TestCase):

    def setUp(self):

        self.session_id = uuid4()

        self.buffer = OCRResultBuffer()

        self.app = FastAPI()

        self.app.state.recognition_manager = (
            SimpleNamespace(
                get_ocr_results=self.buffer.get_latest
            )
        )

        self.app.include_router(
            router,
            prefix="/api/v1"
        )

        self.client = TestClient(self.app)

        self.addCleanup(self.client.close)

        self.endpoint = (
            "/api/v1/recognition/ocr-results"
        )

    def test_empty_session(self):

        self.buffer.begin_session(
            self.session_id
        )

        response = self.client.get(
            self.endpoint,
            params={
                "session_id": str(self.session_id)
            }
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["results"],
            []
        )

        self.assertEqual(
            response.headers["cache-control"],
            "no-store"
        )

    def test_populated_session(self):

        self.buffer.begin_session(self.session_id)

        self.buffer.publish(
            self.session_id,
            make_result()
        )

        response = self.client.get(
            self.endpoint,
            params={
                "session_id": str(self.session_id)
            }
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["results"][0]["raw_plate"],
            "8กธ4415"
        )

    def test_unknown_session(self):

        response = self.client.get(
            self.endpoint,
            params={
                "session_id": str(uuid4())
            }
        )

        self.assertEqual(response.status_code, 404)

    def test_invalid_session_parameters(self):

        for params in (
            {},
            {"session_id": "invalid"}
        ):

            with self.subTest(params=params):

                response = self.client.get(
                    self.endpoint,
                    params=params
                )

                self.assertEqual(
                    response.status_code,
                    422
                )


if __name__ == "__main__":

    unittest.main()
