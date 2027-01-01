import { apiFetch } from "@/services/api";
import type { OCRResultsSnapshot } from "@/types/ocr";

export function getOCRResults(
  sessionId: string,
  signal?: AbortSignal,
): Promise<OCRResultsSnapshot> {
  const params = new URLSearchParams({
    session_id: sessionId,
  });

  return apiFetch<OCRResultsSnapshot>(
    `/recognition/ocr-results?${params.toString()}`,
    {
      signal,
      cache: "no-store",
    },
  );
}
