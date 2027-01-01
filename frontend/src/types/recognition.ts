
export type RecognitionStatus =
  | "idle"
  | "starting"
  | "running"
  | "stopping"
  | "stopped"
  | "completed"
  | "failed";

export type RecognitionSourceType =
  | "video"
  | "webcam";

export type RecognitionDirection =
  | "entry"
  | "exit";

export interface RecognitionStartRequest {
  source_type: RecognitionSourceType;
  source: string;
  direction: RecognitionDirection;
  frame_interval: number;
  publish: boolean;
}

export interface RecognitionMetrics {
  processed_frames: number;
  source_fps: number;
  actual_fps: number;
  processing_ms: number;
  elapsed_seconds: number;
  tracked_plates: number;
  confirmed_tracks: number;
  total_events: number;
  published_events: number;
  failed_events: number;
}

export interface RecognitionSession {
  session_id: string | null;
  status: RecognitionStatus;
  source_type: RecognitionSourceType | null;
  source: string | null;
  direction: RecognitionDirection | null;
  frame_interval: number | null;
  publish: boolean;
  started_at: string | null;
  finished_at: string | null;
  metrics: RecognitionMetrics;
  error: string | null;
}

export interface RecognitionControlResponse {
  message: string;
  session: RecognitionSession;
}

export const ACTIVE_RECOGNITION_STATUSES:
  readonly RecognitionStatus[] = [
    "starting",
    "running",
    "stopping",
  ];

export function isRecognitionActive(
  status?: RecognitionStatus,
): boolean {
  return (
    status !== undefined &&
    ACTIVE_RECOGNITION_STATUSES.includes(status)
  );
}
