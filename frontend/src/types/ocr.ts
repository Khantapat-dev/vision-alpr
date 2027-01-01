export type OCRConsensusStatus =
  | "pending"
  | "partial"
  | "confirmed";

export interface OCRVoteCandidate {
  value: string;
  votes: number;
  total_votes: number;
  ratio: number;
  is_tied: boolean;
  is_confirmed: boolean;
}

export interface LiveOCRResult {
  track_id: number;
  frame_number: number;

  raw_plate: string | null;
  raw_province: string | null;

  detection_confidence: number;
  plate_confidence: number;
  province_confidence: number;

  sharpness: number;
  ocr_ms: number;

  validation_status: string | null;
  consensus_status: OCRConsensusStatus;

  plate_candidate: OCRVoteCandidate | null;
  province_candidate: OCRVoteCandidate | null;

  confirmed_plate: string | null;
  confirmed_province: string | null;

  total_observations: number;
  consensus_reason: string | null;

  crop_base64: string | null;
  crop_width: number;
  crop_height: number;
}

export interface OCRResultsSnapshot {
  session_id: string;
  results: LiveOCRResult[];
}
