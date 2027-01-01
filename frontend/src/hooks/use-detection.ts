
"use client";

import { useQuery } from "@tanstack/react-query";

import { detectionService } from "@/services/detection.service";

export const detectionKeys = {
  all: ["detection"] as const,

  snapshot: (sessionId: string | null) =>
    [
      ...detectionKeys.all,
      "snapshot",
      sessionId,
    ] as const,
};

export function useDetectionSnapshot(
  sessionId: string | null,
  isActive: boolean,
  hasFrame: boolean,
) {
  return useQuery({
    queryKey: detectionKeys.snapshot(sessionId),

    queryFn: ({ signal }) => {
      if (!sessionId) {
        throw new Error(
          "Recognition session ID is required.",
        );
      }

      return detectionService.getSnapshot(
        sessionId,
        signal,
      );
    },

    enabled: Boolean(sessionId) && hasFrame,

    staleTime: 0,

    retry: false,

    refetchInterval: isActive ? 500 : false,

    refetchIntervalInBackground: false,

    refetchOnWindowFocus: true,
  });
}
