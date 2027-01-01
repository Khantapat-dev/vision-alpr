
import { apiFetch } from "@/services/api";

import type { StreamingStatus } from "@/types/streaming";

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL ??
  "http://127.0.0.1:8000/api/v1"
).replace(/\/+$/, "");

export const streamingService = {
  getStatus(signal?: AbortSignal) {
    return apiFetch<StreamingStatus>(
      "/recognition/stream/status",
      { signal },
    );
  },

  getStreamUrl(sessionId: string) {
    const params = new URLSearchParams({
      session_id: sessionId,
    });

    return `${API_URL}/recognition/stream?${params}`;
  },

  getFrameUrl(
    sessionId: string,
    sequence: number,
  ) {
    const params = new URLSearchParams({
      session_id: sessionId,
      sequence: String(sequence),
    });

    return `${API_URL}/recognition/stream/frame?${params}`;
  },
};
