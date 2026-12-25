
export interface ConnectionEstablishedEvent {
  type: "connection.established";
  timestamp: string;
}

export interface ParkingSessionChangedEvent {
  type: "parking.session_changed";
  timestamp: string;
  data: {
    event_id: string;
    action: "session_created" | "session_completed";
    session_id: string;
    plate: string;
    province: string;
    parking_fee: string | null;
  };
}

export interface PongEvent {
  type: "pong";
}

export type WebSocketEvent =
  | ConnectionEstablishedEvent
  | ParkingSessionChangedEvent
  | PongEvent;

export type WebSocketStatus =
  | "connecting"
  | "connected"
  | "disconnected";
