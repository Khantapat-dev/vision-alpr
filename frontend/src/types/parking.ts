
export type ParkingStatus = "active" | "completed";

export interface ParkingSession {
  id: string;
  plate: string;
  province: string;
  plate_key: string;
  location: string;
  entry_at: string;
  exit_at: string | null;
  status: ParkingStatus;
  duration_minutes: number;
  parking_fee: string;
  estimated_fee: string;
  remark: string | null;
}

export interface ParkingSummary {
  total_sessions: number;
  active_sessions: number;
  completed_sessions: number;
  overtime_sessions: number;
  total_parking_fee: string;
}

export interface ParkingSessionParams {
  page?: number;
  page_size?: number;
  search?: string;
  status?: ParkingStatus;
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
}

export type ParkingSessionResponse =
  PaginatedResponse<ParkingSession>;
