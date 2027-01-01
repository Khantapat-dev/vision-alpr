
"use client";

import { useQuery } from "@tanstack/react-query";

import { streamingService } from "@/services/streaming.service";

export const streamingKeys = {
  all: ["streaming"] as const,

  status: (sessionId: string | null) =>
    [
      ...streamingKeys.all,
      "status",
      sessionId,
    ] as const,
};

export function useStreamingStatus(
  sessionId: string | null,
  isActive: boolean,
) {
  return useQuery({
    queryKey: streamingKeys.status(sessionId),

    queryFn: ({ signal }) =>
      streamingService.getStatus(signal),

    enabled: Boolean(sessionId),

    staleTime: 0,

    refetchInterval: isActive ? 500 : 5000,

    refetchIntervalInBackground: false,

    refetchOnWindowFocus: true,
  });
}
