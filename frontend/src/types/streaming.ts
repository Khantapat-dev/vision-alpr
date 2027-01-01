
export type StreamingStatus = {
  session_id: string | null;
  active: boolean;
  has_frame: boolean;
  sequence: number;
  frame_number: number;
  width: number | null;
  height: number | null;
  max_fps: number;
  jpeg_quality: number;
};
