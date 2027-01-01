
export type DetectionStatus =
  | "pending"
  | "partial"
  | "confirmed";

export type DetectionBoundingBox = {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
};

export type DetectionMetadata = {
  track_id: number;
  bbox: DetectionBoundingBox;
  confidence: number;
  sharpness: number;
  status: DetectionStatus;
  ocr_executed: boolean;
};

export type DetectionSnapshot = {
  session_id: string;
  frame_number: number;
  width: number;
  height: number;
  detections: DetectionMetadata[];
};
