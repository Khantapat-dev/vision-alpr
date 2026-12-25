Vision — Intelligent Parking Management
Vision — Intelligent Parking Management

Vision is an Automatic License Plate Recognition (ALPR) and parking management system designed for Thai license plates.

The system combines computer vision, object tracking, optical character recognition, backend business logic, and a real-time dashboard to automate vehicle entry and exit recording.

Developed as a personal full-stack and computer vision portfolio project.

Features

AI Recognition Engine

- YOLO-based license plate detection.
- ByteTrack object tracking.
- Thai license plate and province recognition using PaddleOCR.
- License plate normalization and format validation.
- Fuzzy matching for Thai province correction.
- Confidence-based recognition validation.
- Track-based OCR scheduling to reduce redundant inference.
- Multi-frame voting and consensus-based recognition.
- Duplicate recognition event prevention.
- Recognition event publishing through REST API.

Parking Management

- Automatic vehicle entry and exit recording.
- Parking session lifecycle management.
- Configurable free parking duration and hourly rate.
- Automatic parking fee calculation.
- Estimated fees for active parking sessions.
- Transaction management and database constraints.
- Idempotent recognition event processing.

Real-time Dashboard

- Parking summary cards.
- Vehicle entry and exit history.
- License plate search.
- Parking status filtering.
- Server-side pagination.
- WebSocket-based updates.
- Automatic WebSocket reconnection.
- Periodic data refresh.
- Responsive layout.
- Asia/Bangkok timezone display.

Technology Stack

Layer	Technologies
Frontend	Next.js, React, TypeScript
UI	Tailwind CSS, shadcn/ui, Lucide
State Management	TanStack Query
Backend	Python 3.11, FastAPI
Computer Vision	OpenCV, Ultralytics YOLO
Object Tracking	ByteTrack
OCR	PaddleOCR
AI Acceleration	PyTorch, Apple Metal Performance Shaders
Database	PostgreSQL 17
ORM	SQLAlchemy
Database Migration	Alembic
Real-time Communication	WebSocket
Infrastructure	Docker Compose
Testing	Python unittest, FastAPI TestClient

System Architecture

flowchart TD
    A[Video Source] --> B[OpenCV Frame Capture]
    B --> C[YOLO License Plate Detection]
    C --> D[ByteTrack Object Tracking]
    D --> E[OCR Scheduler]
    E --> F[PaddleOCR]
    F --> G[Normalization and Validation]
    G --> H[Multi-frame Consensus]
    H --> I[Recognition Event Service]
    I --> J[FastAPI REST API]
    J --> K[Parking Session Service]
    K --> L[(PostgreSQL)]
    K --> M[Parking Fee Service]
    J --> N[WebSocket Manager]
    N --> O[Next.js Dashboard]
    L --> P[Parking Query API]
    P --> O

The recognition engine runs separately from the backend API. Confirmed recognition events are published to FastAPI, where parking sessions are processed and persisted.

The frontend retrieves parking records through REST API and receives session-change notifications through WebSocket.

Recognition Pipeline

1. Capture video frames using OpenCV.
2. Detect license plates using a plate-specific YOLO model.
3. Assign tracking IDs using ByteTrack.
4. Evaluate crop quality and OCR scheduling conditions.
5. Extract license plate and province text using PaddleOCR.
6. Normalize and validate recognized text.
7. Aggregate recognition evidence across multiple frames.
8. Generate an event when consensus requirements are satisfied.
9. Publish the event to the backend API.
10. Update the parking session and notify connected dashboards.

Parking Business Rules

- A vehicle can have only one active parking session.
- An entry event creates a new session when no active session exists.
- An exit event completes the corresponding active session.
- Duplicate event IDs do not create duplicate records.
- Exit timestamps cannot precede entry timestamps.
- Parking is free for the first 120 minutes by default.
- Additional parking time is charged at THB 20 per started hour.
- Parking rates and free parking duration are configurable.

Parking Fee Examples

Parking Duration	Fee
1 hour	THB 0
2 hours	THB 0
2 hours 1 minute	THB 20
3 hours	THB 20
3 hours 30 minutes	THB 40
5 hours 18 minutes	THB 80

Database Design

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

The database uses unique constraints, foreign keys, transaction management, and a partial unique index to protect parking session consistency.

Performance Benchmark

The recognition pipeline was evaluated on a MacBook Pro with Apple Silicon using MPS acceleration for YOLO and CPU inference for PaddleOCR.

Test Video

Property	Value
Resolution	960 × 540
Source FPS	30.06
Total Frames	205
Video Duration	6.82 seconds

Pipeline Performance

Pipeline	Processing FPS
Initial Recognition Pipeline	8.63
Tracking and OCR Scheduling	31.48
Integrated Recognition and API Pipeline	33.24

Optimized Pipeline Results

Metric	Result
Processed Frames	205
Unique Tracks	4
Tracking Observations	150
OCR Executions	28
Skipped OCR Operations	122
OCR Workload Reduction	81.33%
Processing Time	6.17 seconds
Average Pipeline Time	29.30 ms
Processing Speedup	Approximately 3.85×
Confirmed Recognition Events	1
Successfully Published Events	1
Failed Published Events	0

These results represent a single local test video. The pipelines use different OCR scheduling and recognition acceptance conditions. The results are not a general accuracy benchmark or a production performance guarantee.

Automated Testing

The backend contains 74 automated tests covering business logic, recognition consensus, database integration, REST API, and WebSocket communication.

Test Category	Passed
Plate Consensus	12/12
Recognition Events	8/8
Database Integration	11/11
Parking Fee Calculation	16/16
Parking Session Service	12/12
REST API	12/12
WebSocket	3/3
Total	74/74

Frontend TypeScript checking, ESLint, and production build also passed during local development.

Project Structure

vision/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── constants/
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
│   ├── requirements-vision.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   ├── components/
│   │   ├── hooks/
│   │   ├── lib/
│   │   ├── providers/
│   │   ├── services/
│   │   └── types/
│   └── .env.example
├── datasets/          # Local only
├── samples/           # Local only
├── weights/           # Local only
├── docker-compose.yml
├── .env.example
└── README.md

Getting Started

Prerequisites

- Python 3.11
- Node.js 20.9 or newer
- npm
- Docker and Docker Compose
- Compatible license plate detection model weights
- A suitable video file for recognition testing

The project was developed and tested on macOS with Apple Silicon. Other platforms may require adjustments to AI dependencies.

1. Configure PostgreSQL

From the project root:

cp .env.example .env
docker compose up -d

2. Configure the Backend

cd backend

python3.11 -m venv .venv-vision
source .venv-vision/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements-vision.txt

cp .env.example .env

3. Initialize the Database

python -m alembic upgrade head
python -m scripts.seed_database

The seed script creates the entry and exit camera configurations.

4. Start the Backend

python -m uvicorn app.main:app \
  --host 127.0.0.1 \
  --port 8000

API documentation:

http://127.0.0.1:8000/docs

5. Start the Frontend

Open a separate terminal:

cd frontend

cp .env.example .env.local

npm ci
npm run dev

Dashboard:

http://localhost:3000

6. Prepare AI Model Weights

Create the following local directories:

mkdir -p weights samples/videos

Place compatible, legally obtained license plate detection weights at:

weights/license-plate-finetune-v1n.pt

Place an authorized test video at:

samples/videos/car.mp4

Model weights, datasets, and sample videos are not distributed with this repository. The original detector checkpoint must be obtained separately. PaddleOCR may download its required model files during initialization.

7. Simulate Vehicle Entry

With the backend running, execute from the backend directory:

python -m scripts.run_recognition \
  ../samples/videos/car.mp4 \
  --frame-interval 5 \
  --direction entry \
  --publish

8. Simulate Vehicle Exit

python -m scripts.run_recognition \
  ../samples/videos/car.mp4 \
  --frame-interval 5 \
  --direction exit \
  --publish

The same video can be used to demonstrate the entry and exit lifecycle. Event timestamps represent recognition processing time rather than the original video recording time.

API Endpoints

Method	Endpoint	Description
GET	/api/v1/health	Application health
GET	/api/v1/health/database	Database health
GET	/api/v1/cameras	Camera configurations
POST	/api/v1/recognitions	Process recognition event
GET	/api/v1/recognitions	Recognition history
GET	/api/v1/parking/sessions	Parking session history
GET	/api/v1/parking/summary	Parking statistics
WS	/api/v1/ws	Real-time notifications

Running Tests

Backend:

cd backend
source .venv-vision/bin/activate

python -m unittest discover -s tests -v

A running PostgreSQL database with the required migrations and seeded cameras is necessary for integration tests.

Frontend:

cd frontend

npx tsc --noEmit
npm run lint
npm run build

Research and Development

The experiments directory documents the development process, including:

- OpenCV image and video processing.
- CPU and MPS performance benchmarking.
- License plate detection and cropping.
- EasyOCR and PaddleOCR comparison.
- OCR preprocessing experiments.
- Thai text normalization.
- Province correction.
- Recognition validation.
- Object tracking.
- OCR scheduling.
- Multi-frame recognition consensus.

These scripts represent research and development stages and may require additional dependencies or local test assets.

Known Limitations

- Thai province recognition remains sensitive to image quality and viewing angles.
- The test video produced one fully confirmed recognition from four tracked objects.
- The system has not been evaluated on a large independent dataset.
- The current implementation targets common Thai license plate formats.
- Camera direction is configured explicitly rather than inferred from vehicle movement.
- Video simulation uses processing timestamps.
- The current system is designed for a single parking area.
- WebSocket connection management is local to the API process.
- Recognition publishing does not provide a durable offline event queue.
- Authentication, payment processing, and physical barrier control are outside the MVP scope.
- Model weights and private test assets must be obtained separately.
- This project is a local development prototype, not a production-ready parking system.

Future Improvements

- Improve Thai license plate and province recognition.
- Perspective correction and adaptive OCR preprocessing.
- Expand evaluation datasets.
- Support multiple simultaneous camera streams.
- Asynchronous recognition workers.
- Durable event delivery and retry mechanisms.
- Authentication and role-based access control.
- Parking rate policies and payment integration.

Author

Khantapat Tangthanapanich

Full Stack Developer

GitHub: https://github.com/Khantapat-dev