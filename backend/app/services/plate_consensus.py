
from collections import Counter
from math import isfinite

from app.core.recognition_validation import (
    RecognitionResult,
    RecognitionStatus
)

from app.schemas.consensus import (
    ConsensusConfig,
    ConsensusStatus,
    TrackConsensusState,
    VoteCandidate,
    ConsensusResult
)


class PlateConsensusService:

    def __init__(
        self,
        config: ConsensusConfig | None = None
    ):

        self.config = config or ConsensusConfig()

        self.states: dict[int, TrackConsensusState] = {}


    def get_state(
        self,
        track_id: int
    ) -> TrackConsensusState:

        if track_id not in self.states:

            self.states[track_id] = TrackConsensusState(
                track_id=track_id
            )

        return self.states[track_id]


    @staticmethod
    def _valid_confidence(
        value: float,
        minimum: float
    ) -> bool:

        return (
            isfinite(value)
            and minimum <= value <= 1.0
        )


    def _is_plate_eligible(
        self,
        recognition: RecognitionResult
    ) -> bool:

        return (
            recognition.status
            in (
                RecognitionStatus.ACCEPTED,
                RecognitionStatus.RETRY
            )
            and recognition.plate_valid
            and bool(recognition.plate)
            and self._valid_confidence(
                recognition.plate_confidence,
                self.config.min_plate_confidence
            )
        )


    def _is_province_eligible(
        self,
        recognition: RecognitionResult
    ) -> bool:

        return (
            recognition.province is not None
            and bool(recognition.province)
            and self._valid_confidence(
                recognition.province_confidence,
                self.config.min_province_confidence
            )
        )


    def _select_candidate(
        self,
        votes: Counter[str],
        min_votes: int,
        min_ratio: float
    ) -> VoteCandidate | None:

        if not votes:
            return None

        ranked = sorted(
            votes.items(),
            key=lambda item: (-item[1], item[0])
        )

        value, count = ranked[0]

        total_votes = sum(votes.values())

        ratio = count / total_votes

        is_tied = (
            len(ranked) > 1
            and ranked[1][1] == count
        )

        is_confirmed = (
            count >= min_votes
            and ratio >= min_ratio
            and not is_tied
        )

        return VoteCandidate(
            value=value,
            votes=count,
            total_votes=total_votes,
            ratio=ratio,
            is_tied=is_tied,
            is_confirmed=is_confirmed
        )


    def observe(
        self,
        track_id: int,
        frame_number: int,
        recognition: RecognitionResult
    ) -> ConsensusResult:

        if frame_number < 1:
            raise ValueError("Invalid frame number")

        state = self.get_state(track_id)

        # Prevent duplicate votes from the same frame

        if frame_number in state.processed_frames:

            return self.evaluate(track_id)

        state.processed_frames.add(frame_number)

        state.total_observations += 1

        # Validate plate evidence

        if not self._is_plate_eligible(recognition):

            return self.evaluate(track_id)

        plate = recognition.plate

        state.plate_votes[plate] += 1

        state.eligible_plate_observations += 1

        # Validate province evidence

        if self._is_province_eligible(recognition):

            province = recognition.province

            if plate not in state.province_votes:

                state.province_votes[plate] = Counter()

            state.province_votes[plate][province] += 1

            state.eligible_province_observations += 1

        return self.evaluate(track_id)


    def evaluate(
        self,
        track_id: int
    ) -> ConsensusResult:

        state = self.get_state(track_id)

        config = self.config

        plate_candidate = self._select_candidate(
            votes=state.plate_votes,
            min_votes=config.min_plate_votes,
            min_ratio=config.min_plate_ratio
        )

        # No confirmed plate yet

        if (
            plate_candidate is None
            or not plate_candidate.is_confirmed
        ):

            return ConsensusResult(
                track_id=track_id,
                status=ConsensusStatus.PENDING,
                plate_candidate=plate_candidate,
                province_candidate=None,
                total_observations=state.total_observations,
                reason="insufficient_plate_evidence"
            )

        # Select province only for the winning plate

        province_votes = state.province_votes.get(
            plate_candidate.value,
            Counter()
        )

        province_candidate = self._select_candidate(
            votes=province_votes,
            min_votes=config.min_province_votes,
            min_ratio=config.min_province_ratio
        )

        # Plate confirmed, province still uncertain

        if (
            province_candidate is None
            or not province_candidate.is_confirmed
        ):

            return ConsensusResult(
                track_id=track_id,
                status=ConsensusStatus.PARTIAL,
                plate_candidate=plate_candidate,
                province_candidate=province_candidate,
                total_observations=state.total_observations,
                reason="insufficient_province_evidence"
            )

        # Both plate and province confirmed

        return ConsensusResult(
            track_id=track_id,
            status=ConsensusStatus.CONFIRMED,
            plate_candidate=plate_candidate,
            province_candidate=province_candidate,
            total_observations=state.total_observations,
            reason="consensus_confirmed"
        )


    def get_results(self) -> list[ConsensusResult]:

        return [
            self.evaluate(track_id)
            for track_id in sorted(self.states)
        ]


    def remove_track(
        self,
        track_id: int
    ) -> None:

        self.states.pop(track_id, None)


    def reset(self) -> None:

        self.states.clear()
