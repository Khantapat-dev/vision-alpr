
import { apiFetch } from "@/services/api";

import type { DetectionSnapshot } from "@/types/detection";

export const detectionService = {
  getSnapshot(
    sessionId: string,
    signal?: AbortSignal,
  ) {
    const params = new URLSearchParams({
      session_id: sessionId,
    });

    return apiFetch<DetectionSnapshot>(
      `/recognition/detections?${params.toString()}`,
      {
        signal,
        cache: "no-store",
      },
    );
  },
};
