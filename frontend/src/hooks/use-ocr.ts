"use client";

import { useQuery } from "@tanstack/react-query";

import { getOCRResults } from "@/services/ocr.service";

export function useOCRResults(
  sessionId: string | null,
  isActive: boolean,
  enabled = true,
) {
  return useQuery({
    queryKey: [
      "recognition",
      "ocr-results",
      sessionId,
      isActive,
    ],

    queryFn: ({ signal }) =>
      getOCRResults(sessionId!, signal),

    enabled: Boolean(sessionId) && enabled,

    refetchInterval: isActive ? 750 : false,

    refetchOnWindowFocus: true,

    staleTime: 0,

    retry: 1,
  });
}
