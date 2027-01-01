
import { apiFetch } from "@/services/api";

import type {
  RecognitionSession,
  RecognitionStartRequest,
  RecognitionControlResponse,
} from "@/types/recognition";

export const recognitionService = {
  getStatus(signal?: AbortSignal) {
    return apiFetch<RecognitionSession>(
      "/recognition/status",
      { signal },
    );
  },

  startRecognition(
    payload: RecognitionStartRequest,
  ) {
    return apiFetch<RecognitionControlResponse>(
      "/recognition/start",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      },
    );
  },

  stopRecognition() {
    return apiFetch<RecognitionControlResponse>(
      "/recognition/stop",
      {
        method: "POST",
      },
    );
  },
};
