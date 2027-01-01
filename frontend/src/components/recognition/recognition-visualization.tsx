
"use client";

import { DetectionPanel } from "./detection-panel";
import { LiveVideoPreview } from "./live-video-preview";
import { OverlayControls } from "./overlay-controls";
import { OCRResultsPanel } from "./ocr-results-panel";

import { useStreamingStatus } from "@/hooks/use-streaming";

import {
  isRecognitionActive,
  type RecognitionSession,
} from "@/types/recognition";

type RecognitionVisualizationProps = {
  session?: RecognitionSession;
  statusUnavailable?: boolean;
};

export function RecognitionVisualization({
  session,
  statusUnavailable = false,
}: RecognitionVisualizationProps) {
  const sessionId = session?.session_id ?? null;

  const isActive = isRecognitionActive(
    session?.status,
  );

  const streaming = useStreamingStatus(
    sessionId,
    isActive,
  );

  const streamingSnapshot =
    sessionId &&
    streaming.data?.session_id === sessionId
      ? streaming.data
      : undefined;

  const hasFrame = Boolean(
    streamingSnapshot?.has_frame,
  );

  const detectionUnavailable =
    statusUnavailable ||
    (Boolean(sessionId) && streaming.isError);

  return (
    <div className="min-w-0 space-y-4">
      <LiveVideoPreview
        session={session}
        statusUnavailable={statusUnavailable}
      />

      <OCRResultsPanel
        sessionId={sessionId}
        isActive={isActive}
        statusUnavailable={statusUnavailable}
      />

      <div className="grid min-w-0 items-start gap-4 xl:grid-cols-2">
        <div className="min-w-0">
          <OverlayControls />
        </div>

        <div className="min-w-0">
          <DetectionPanel
            sessionId={sessionId}
            isActive={isActive}
            hasFrame={hasFrame}
            statusUnavailable={
              detectionUnavailable
            }
          />
        </div>
      </div>
    </div>
  );
}
