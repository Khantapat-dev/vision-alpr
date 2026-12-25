
import unittest

from app.services.plate_consensus import (
    PlateConsensusService
)

from app.schemas.consensus import (
    ConsensusStatus
)

from app.core.recognition_validation import (
    RecognitionInput,
    validate_recognition
)


class TestPlateConsensus(unittest.TestCase):

    def setUp(self):

        self.service = PlateConsensusService()

    def observe(
        self,
        frame,
        plate="8กธ4415",
        province="กรุงเทพมหานคร",
        plate_confidence=0.95,
        province_confidence=0.95,
        track_id=1
    ):

        recognition = validate_recognition(
            RecognitionInput(
                raw_plate=plate,
                raw_province=province,
                plate_confidence=plate_confidence,
                province_confidence=province_confidence
            )
        )

        return self.service.observe(
            track_id=track_id,
            frame_number=frame,
            recognition=recognition
        )

    def test_pending(self):

        result = self.observe(1)

        self.assertEqual(
            result.status,
            ConsensusStatus.PENDING
        )

    def test_partial(self):

        for frame in range(1, 4):

            result = self.observe(
                frame,
                province="",
                province_confidence=0.0
            )

        self.assertEqual(
            result.status,
            ConsensusStatus.PARTIAL
        )

        self.assertEqual(result.plate, "8กธ4415")
        self.assertIsNone(result.plate_key)

    def test_confirmed(self):

        for frame in range(1, 4):
            result = self.observe(frame)

        self.assertEqual(
            result.status,
            ConsensusStatus.CONFIRMED
        )

        self.assertEqual(
            result.plate_key,
            "8กธ4415:กรุงเทพมหานคร"
        )

    def test_duplicate_frame(self):

        self.observe(1)
        self.observe(1)
        self.observe(1)

        state = self.service.get_state(1)

        self.assertEqual(
            state.total_observations, 1
        )

        self.assertEqual(
            state.plate_votes["8กธ4415"], 1
        )

    def test_low_confidence(self):

        self.observe(
            1,
            plate_confidence=0.50
        )

        state = self.service.get_state(1)

        self.assertEqual(
            state.eligible_plate_observations, 0
        )

    def test_invalid_plate(self):

        self.observe(
            1,
            plate="INVALID"
        )

        state = self.service.get_state(1)

        self.assertEqual(
            state.eligible_plate_observations, 0
        )

    def test_conflicting_plate(self):

        for frame in range(1, 4):
            self.observe(frame)

        result = self.observe(
            4,
            plate="8กธ4416"
        )

        self.assertEqual(
            result.status,
            ConsensusStatus.CONFIRMED
        )

        self.assertAlmostEqual(
            result.plate_candidate.ratio,
            0.75
        )

    def test_tied_plate(self):

        for frame in range(1, 4):
            self.observe(frame)

        for frame in range(4, 7):

            result = self.observe(
                frame,
                plate="8กธ4416"
            )

        self.assertEqual(
            result.status,
            ConsensusStatus.PENDING
        )

        self.assertTrue(
            result.plate_candidate.is_tied
        )

    def test_province_conflict(self):

        self.observe(1)
        self.observe(2)

        result = self.observe(
            3,
            province="นนทบุรี"
        )

        self.assertEqual(
            result.status,
            ConsensusStatus.PARTIAL
        )

        self.assertAlmostEqual(
            result.province_candidate.ratio,
            2 / 3
        )

    def test_province_isolated_by_plate(self):

        for frame in range(1, 4):

            self.observe(
                frame,
                province="",
                province_confidence=0.0
            )

        result = self.observe(
            4,
            plate="8กธ4416",
            province="นนทบุรี"
        )

        self.assertEqual(
            result.status,
            ConsensusStatus.PARTIAL
        )

        self.assertIsNone(
            result.province_candidate
        )

    def test_track_isolation(self):

        self.observe(1, track_id=1)
        self.observe(2, track_id=1)

        result = self.observe(
            1,
            track_id=2
        )

        self.assertEqual(
            result.status,
            ConsensusStatus.PENDING
        )

        self.assertEqual(
            result.plate_candidate.votes, 1
        )

    def test_reset(self):

        self.observe(1)

        self.service.reset()

        self.assertEqual(
            len(self.service.states), 0
        )


if __name__ == "__main__":
    unittest.main()
