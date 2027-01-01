
export type OverlayOptions = {
  enabled: boolean;
  show_bounding_box: boolean;
  show_track_id: boolean;
  show_confidence: boolean;
  show_status: boolean;
};

export const DEFAULT_OVERLAY_OPTIONS: OverlayOptions = {
  enabled: true,
  show_bounding_box: true,
  show_track_id: true,
  show_confidence: true,
  show_status: true,
};
