# Vision — Intelligent Parking Management

An AI-powered Automatic License Plate Recognition
(ALPR) and parking management system designed for
Thai license plates.

Vision combines computer vision, real-time video
processing, backend business logic, and a responsive
web dashboard to automate vehicle entry, exit,
and parking fee calculation.

Developed as a personal Full Stack and Computer
Vision portfolio project.

## Screenshots

### Parking Management Dashboard

![Parking Management Dashboard](docs/images/parking-dashboard.png)

### Live License Plate Detection

![Live License Plate Detection](docs/images/live-recognition.png)

### Live OCR and Multi-frame Consensus

![Live OCR and Multi-frame Consensus](docs/images/ocr-results.png)

### Recognition Source Control

![Recognition Source Control](docs/images/recognition-control.png)

### Detection Overlay and Metrics

![Detection Overlay and Metrics](docs/images/detection-metrics.png)

## Features

### AI Recognition Engine

- YOLO-based license plate detection.
- ByteTrack multi-object tracking.
- Thai license plate and province recognition with PaddleOCR.
- License plate normalization and format validation.
- Fuzzy matching for Thai province correction.
- Confidence-based recognition validation.
- Track-based OCR scheduling.
- Multi-frame consensus and voting.
- Duplicate recognition prevention.
- Apple Silicon MPS acceleration for YOLO.

### Live Recognition Workspace

- Video file upload and source selection.
- Local webcam recognition.
- Start and stop recognition from the dashboard.
- Real-time annotated video streaming using MJPEG.
- Configurable bounding boxes, track IDs, and detection status.
- Live OCR results and cropped license plate previews.
- Detection confidence and OCR confidence indicators.
- Multi-frame consensus inspection by track.
- Real-time processing metrics.
- Session isolation and concurrent session protection.
- Final frame and OCR result retention after completion.
- Test mode without database modification.

### Parking Management

- Automated vehicle entry and exit recording.
- Parking session lifecycle management.
- Configurable parking fee policies.
- Current parking duration and estimated fees.
- Duplicate event protection.
- Transaction management and database constraints.

### Dashboard

- Parking summary cards.
- Vehicle entry and exit history.
- License plate search and status filters.
- Server-side pagination.
- WebSocket-based updates.
- Responsive layout.
- Asia/Bangkok timezone display.

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Frontend | Next.js, React, TypeScript |
| UI | Tailwind CSS, shadcn/ui, Lucide |
| State Management | TanStack Query |
| Backend | Python 3.11, FastAPI |
| Computer Vision | OpenCV, Ultralytics YOLO |
| Object Tracking | ByteTrack |
| OCR | PaddleOCR |
| AI Acceleration | PyTorch, Apple MPS |
| Database | PostgreSQL 17 |
| ORM | SQLAlchemy |
| Migrations | Alembic |
| Real-time Video | MJPEG, HTTP Streaming |
| Real-time Events | WebSocket |
| Infrastructure | Docker Compose |
| Testing | unittest, FastAPI TestClient |
| Version Control | Git, GitHub |

## System Architecture

```mermaid
flowchart TD
    UI[Next.js Dashboard] --> API[FastAPI]
    UI --> UP[Video Management API]

    UP --> SRC[Local Video Storage]
    API --> RM[Recognition Manager]

    SRC --> RUN[Recognition Runner]
    CAM[Local Webcam] --> RUN
    RM --> RUN

    RUN --> YOLO[YOLO Plate Detection]
    YOLO --> TRACK[ByteTrack Tracking]
    TRACK --> SCHED[OCR Scheduler]
    SCHED --> OCR[PaddleOCR]
    OCR --> VALID[Normalization and Validation]
    VALID --> CONS[Multi-frame Consensus]

    TRACK --> META[Detection Metadata]
    CONS --> META
    META --> JPEG[Annotated JPEG Frames]
    JPEG --> STREAM[MJPEG Streaming]
    STREAM --> UI

    OCR --> OR[Live OCR Results and Plate Crops]
    CONS --> OR
    OR --> UI

    CONS --> EVENT[Recognition Event Service]
    EVENT --> API
    API --> PS[Parking Session Service]
    PS --> FEE[Parking Fee Service]
    PS --> DB[(PostgreSQL)]
    PS --> WS[WebSocket Notifications]
    WS --> UI
    DB --> API
```

The dashboard controls a background recognition
session managed by FastAPI.

The recognition runner processes video files or local
camera frames using the same computer vision pipeline.

Annotated frames, detection metadata, and OCR results
are exposed through streaming and REST endpoints.

Confirmed recognition events can be published to the
parking management API when publish mode is enabled.

## Recognition Pipeline

1. Capture frames using OpenCV.
2. Detect license plates using a plate-specific YOLO model.
3. Track detected plates using ByteTrack.
4. Evaluate whether OCR should be executed.
5. Extract plate and province text using PaddleOCR.
6. Normalize and validate recognized text.
7. Aggregate recognition evidence across frames.
8. Create a recognition event after consensus confirmation.
9. Publish the event when publish mode is enabled.
10. Update the parking session and notify the dashboard.

## Recognition States

| Status | Description |
| --- | --- |
| Pending | Insufficient recognition evidence |
| Partial | Some recognition evidence has been confirmed |
| Confirmed | Plate and province satisfy consensus requirements |

Only fully confirmed recognition results are eligible
to generate parking events.

The latest raw OCR attempt is displayed separately
from the consensus result.

## Parking Business Rules

- A vehicle can have only one active parking session.
- An entry event creates a new parking session.
- An exit event completes an existing active session.
- Duplicate events must not create duplicate records.
- Exit timestamps cannot precede entry timestamps.
- Parking is free for the first 120 minutes by default.
- Additional time is charged at THB 20 per started hour.
- Both the free period and hourly rate are configurable.

### Parking Fee Examples

| Duration | Fee |
| --- | ---: |
| 1 hour | THB 0 |
| 2 hours | THB 0 |
| 2 hours 1 minute | THB 20 |
| 3 hours | THB 20 |
| 3 hours 30 minutes | THB 40 |
| 5 hours 18 minutes | THB 80 |

## Database Design

```mermaid
erDiagram
    CAMERAS ||--o{ RECOGNITION_EVENTS : generates
    RECOGNITION_EVENTS ||--o| PARKING_SESSIONS : entry_event
    RECOGNITION_EVENTS o|--o| PARKING_SESSIONS : exit_event

    CAMERAS {
        string id PK
        string name
        string location
        string direction
        boolean is_active
    }

    RECOGNITION_EVENTS {
        uuid id PK
        string camera_id FK
        string plate
        string province
        string plate_key
        string direction
        int track_id
        int frame_number
        datetime detected_at
    }

    PARKING_SESSIONS {
        uuid id PK
        uuid entry_event_id FK
        uuid exit_event_id FK
        string plate
        string province
        string plate_key
        string location
        datetime entry_at
        datetime exit_at
        decimal parking_fee
        string status
    }
```

Database consistency is protected through foreign keys,
unique constraints, transaction management, and a
partial unique index for active parking sessions.

## Performance Benchmark

The following results were measured during development
on a MacBook Pro with Apple Silicon, using MPS for
YOLO and CPU inference for PaddleOCR.

### Sample Video Evaluation

| Metric | Result |
| --- | ---: |
| Resolution | 960 x 540 |
| Video duration | 6.82 seconds |
| Source FPS | 30.06 |
| Processed frames | 205 |
| Unique tracked plates | 4 |
| Tracking observations | 150 |
| OCR executions | 28 |
| Skipped OCR operations | 122 |
| OCR workload reduction | 81.33% |
| Fully confirmed plates | 1 |

### Pipeline Optimization

| Pipeline | Processing FPS |
| --- | ---: |
| Initial recognition pipeline | 8.63 |
| Tracking and OCR scheduling | 31.48 |
| Integrated recognition and API pipeline | 33.24 |

The integrated recognition pipeline achieved approximately
3.85x higher processing FPS than the initial pipeline
in this local experiment.

These measurements represent one sample video and
different pipeline configurations. They are not an
overall recognition accuracy benchmark or a production
performance guarantee.

## Getting Started

### Prerequisites

- Python 3.11
- Node.js and npm compatible with the frontend dependencies
- Docker and Docker Compose
- Compatible license plate detection model weights
- An authorized test video or a local webcam

The project was developed and tested on macOS with
Apple Silicon. Other platforms may require adjustments
to AI dependencies and camera configuration.

### 1. Configure PostgreSQL

From the project root:

```bash
cp .env.example .env
docker compose up -d
```

### 2. Configure the Backend

```bash
cd backend

python3.11 -m venv .venv-vision
source .venv-vision/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements-vision.txt

cp .env.example .env
```

Review the environment configuration before starting
the application.

### 3. Initialize the Database

```bash
python -m alembic upgrade head
python -m scripts.seed_database
```

The seed script creates entry and exit camera
configurations.

### 4. Prepare Model Weights

From the project root:

```bash
mkdir -p weights samples/videos
```

Place compatible license plate detector weights at:

```text
weights/license-plate-finetune-v1n.pt
```

For sample video recognition, place an authorized video at:

```text
samples/videos/car.mp4
```

Model weights, private datasets, and sample videos
are not included in the repository.

The detector checkpoint must be obtained separately.
PaddleOCR may download its required models during
initialization.

### 5. Start the Backend

```bash
cd backend
source .venv-vision/bin/activate

python -m uvicorn app.main:app \
  --host 127.0.0.1 \
  --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

### 6. Start the Frontend

Open a separate terminal:

```bash
cd frontend

cp .env.example .env.local

npm ci
npm run dev
```

Dashboard:

http://localhost:3000

### 7. Run Recognition from the Dashboard

1. Select Video File or Webcam.
2. Choose an existing video, upload a video,
   or select a local camera index.
3. Configure the entry or exit direction.
4. Configure the OCR frame interval.
5. Keep publish mode disabled for a test run.
6. Click Start Recognition.
7. Inspect the live preview, detection overlay,
   OCR results, consensus, and processing metrics.
8. Click Stop Recognition to stop a live camera session.

Enable publish mode only when recognition events
should create or update parking records.

Webcam recognition uses a camera connected to the
backend host, not a remote browser camera.

Camera indexes 0-3 are supported by the current
source selector. Availability depends on the host.

### 8. Optional CLI Usage

The recognition engine can also be operated through
the command line.

Vehicle entry:

```bash
cd backend

python -m scripts.run_recognition \
  ../samples/videos/car.mp4 \
  --frame-interval 5 \
  --direction entry \
  --publish
```

Vehicle exit:

```bash
python -m scripts.run_recognition \
  ../samples/videos/car.mp4 \
  --frame-interval 5 \
  --direction exit \
  --publish
```

Event timestamps represent processing time rather than
the original video recording time.

## API Overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /api/v1/health | Application health |
| GET | /api/v1/health/database | Database health |
| GET | /api/v1/cameras | Camera configurations |
| GET | /api/v1/videos | Available videos |
| POST | /api/v1/videos | Upload a video |
| POST | /api/v1/recognition/start | Start recognition |
| POST | /api/v1/recognition/stop | Stop recognition |
| GET | /api/v1/recognition/status | Session state and metrics |
| GET | /api/v1/recognition/detections | Detection metadata |
| GET | /api/v1/recognition/ocr-results | Live OCR results |
| GET | /api/v1/recognition/overlay | Overlay configuration |
| PUT | /api/v1/recognition/overlay | Update overlay |
| POST | /api/v1/recognitions | Publish recognition event |
| GET | /api/v1/recognitions | Recognition history |
| GET | /api/v1/parking/sessions | Parking session history |
| GET | /api/v1/parking/summary | Parking statistics |
| WS | /api/v1/ws | Real-time parking updates |

Refer to Swagger UI for the complete API specification,
including streaming and additional video management
endpoints.

## Automated Testing

**347 automated backend tests passed** during the final local regression run.

The backend test suite covers:

- Parking fee calculation.
- Parking session business rules.
- Recognition event deduplication.
- Multi-frame consensus.
- Database integration.
- REST APIs and WebSocket communication.
- Recognition runner lifecycle and threading.
- Background recognition session management.
- Video upload and concurrency protection.
- MJPEG streaming and frame buffers.
- Detection metadata and configurable overlays.
- OCR result buffering and crop validation.
- Webcam source validation and lifecycle.

Run backend tests:

```bash
cd backend
source .venv-vision/bin/activate

python -m scripts.run_tests
```

A running PostgreSQL database with the required
migrations and seeded cameras is necessary for
integration tests.

Use an appropriate development/test database.

Frontend validation:

```bash
cd frontend

npx tsc --noEmit
npm run lint
npm run build
```

## Project Structure

```text
vision/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── db/
│   │   ├── models/
│   │   ├── pipelines/
│   │   ├── realtime/
│   │   ├── schemas/
│   │   └── services/
│   ├── alembic/
│   ├── experiments/
│   ├── scripts/
│   ├── tests/
│   └── requirements-vision.txt
├── frontend/
│   └── src/
│       ├── app/
│       ├── components/
│       ├── hooks/
│       ├── lib/
│       ├── providers/
│       ├── services/
│       └── types/
├── datasets/          # Local only
├── samples/           # Local only
├── weights/           # Local only
├── docs/
├── docker-compose.yml
└── README.md
```

## Research and Development

The backend experiments document the development process:

- OpenCV image and video processing.
- CPU and MPS performance benchmarking.
- License plate detection and cropping.
- EasyOCR and PaddleOCR evaluation.
- OCR preprocessing experiments.
- Thai text and province normalization.
- Recognition validation.
- Multi-object tracking.
- OCR scheduling and multi-frame consensus.

## Known Limitations

- Thai OCR accuracy depends on plate size, image
  quality, lighting, and viewing angle.
- Province recognition can prevent otherwise valid
  plate readings from becoming fully confirmed.
- The system has not been evaluated on a large
  independent dataset.
- Recognition currently supports common Thai
  license plate formats.
- Camera direction is explicitly configured rather
  than inferred from vehicle movement.
- Only one recognition session is active at a time.
- Streaming and session state are local to the API process.
- Webcam devices must be connected to the backend host.
- Recognition publishing does not provide a durable
  offline event queue.
- Authentication, payments, and physical barrier
  control are outside the current scope.
- Model weights and private test assets must be
  obtained separately.

Vision is a local portfolio prototype, not a
production-ready parking management system.

## Future Improvements

- Improve Thai plate and province recognition.
- Adaptive OCR preprocessing and perspective correction.
- Larger evaluation datasets.
- Multiple simultaneous camera streams.
- RTSP and IP camera support.
- Automatic vehicle direction detection.
- Durable event delivery and retry mechanisms.
- Authentication and role-based access control.
- Production deployment and observability.

## Author

**Khantapat**

Full Stack Developer

GitHub: https://github.com/Khantapat-dev
