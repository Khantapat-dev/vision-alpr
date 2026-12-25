export type CameraDirection = "entry" | "exit";

export interface Camera {
  id: string;
  name: string;
  location: string;
  direction: CameraDirection;
  is_active: boolean;
  created_at: string;
}