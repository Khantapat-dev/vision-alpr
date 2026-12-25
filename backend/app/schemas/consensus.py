
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum


class ConsensusStatus(str, Enum):

    PENDING = "pending"
    PARTIAL = "partial"
    CONFIRMED = "confirmed"


@dataclass(frozen=True)
class ConsensusConfig:

    min_plate_confidence: float = 0.80
    min_province_confidence: float = 0.70

    min_plate_votes: int = 3
    min_province_votes: int = 2

    min_plate_ratio: float = 0.70
    min_province_ratio: float = 0.70

    def __post_init__(self):

        thresholds = (
            self.min_plate_confidence,
            self.min_province_confidence,
            self.min_plate_ratio,
            self.min_province_ratio
        )

        if not all(
            0 < value <= 1
            for value in thresholds
        ):
            raise ValueError("Invalid threshold")

        if (
            self.min_plate_votes < 1
            or self.min_province_votes < 1
        ):
            raise ValueError("Invalid minimum votes")


@dataclass
class TrackConsensusState:

    track_id: int

    total_observations: int = 0

    eligible_plate_observations: int = 0

    eligible_province_observations: int = 0

    processed_frames: set[int] = field(
        default_factory=set
    )

    plate_votes: Counter[str] = field(
        default_factory=Counter
    )

    province_votes: dict[str, Counter[str]] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class VoteCandidate:

    value: str

    votes: int

    total_votes: int

    ratio: float

    is_tied: bool

    is_confirmed: bool


@dataclass(frozen=True)
class ConsensusResult:

    track_id: int

    status: ConsensusStatus

    plate_candidate: VoteCandidate | None

    province_candidate: VoteCandidate | None

    total_observations: int

    reason: str

    @property
    def plate(self) -> str | None:

        if (
            self.plate_candidate is not None
            and self.plate_candidate.is_confirmed
        ):
            return self.plate_candidate.value

        return None

    @property
    def province(self) -> str | None:

        if (
            self.status == ConsensusStatus.CONFIRMED
            and self.province_candidate is not None
        ):
            return self.province_candidate.value

        return None

    @property
    def is_confirmed(self) -> bool:

        return self.status == ConsensusStatus.CONFIRMED

    @property
    def plate_key(self) -> str | None:

        if not self.is_confirmed:
            return None

        return f"{self.plate}:{self.province}"
