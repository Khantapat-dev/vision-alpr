
"use client";

import { useState } from "react";

import {
  AlertCircle,
  ImageIcon,
  LoaderCircle,
  RefreshCw,
  Video,
  VideoOff,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

import { useStreamingStatus } from "@/hooks/use-streaming";

import { streamingService } from "@/services/streaming.service";

import {
  isRecognitionActive,
  type RecognitionSession,
} from "@/types/recognition";

type LiveVideoPreviewProps = {
  session?: RecognitionSession;
  statusUnavailable?: boolean;
};

type PreviewImageProps = {
  src: string;
  isLive: boolean;
};

function PreviewImage({
  src,
  isLive,
}: PreviewImageProps) {
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  function handleRetry() {
    setLoaded(false);
    setFailed(false);
    setAttempt((previous) => previous + 1);
  }

  const imageUrl = `${src}&attempt=${attempt}`;

  return (
    <div className="relative aspect-video w-full overflow-hidden bg-black">
      {!failed && (
        // MJPEG requires a direct browser image connection.
        // eslint-disable-next-line @next/next/no-img-element
        <img
          key={attempt}
          src={imageUrl}
          alt={
            isLive
              ? "Live license plate recognition"
              : "Latest recognition frame"
          }
          className="absolute inset-0 size-full object-contain"
          onLoad={() => setLoaded(true)}
          onError={() => setFailed(true)}
        />
      )}

      {!loaded && !failed && (
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-3 bg-black/80 text-white">
          <LoaderCircle className="size-7 animate-spin" />

          <p className="text-sm">
            {isLive
              ? "Connecting to live stream..."
              : "Loading latest frame..."}
          </p>
        </div>
      )}

      {failed && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 p-4 text-center text-white">
          <AlertCircle className="size-8 text-red-400" />

          <p className="text-sm font-medium">
            Unable to display recognition preview
          </p>

          <Button
            type="button"
            variant="outline"
            size="sm"
            className="bg-background text-foreground"
            onClick={handleRetry}
          >
            <RefreshCw className="size-4" />
            Retry
          </Button>
        </div>
      )}

      {loaded && !failed && (
        <div className="absolute left-3 top-3 flex items-center gap-2 rounded-md bg-black/70 px-3 py-1.5 text-xs font-medium text-white">
          {isLive ? (
            <>
              <span className="size-2 animate-pulse rounded-full bg-emerald-400" />
              LIVE
            </>
          ) : (
            <>
              <ImageIcon className="size-3.5" />
              LAST FRAME
            </>
          )}
        </div>
      )}
    </div>
  );
}

export function LiveVideoPreview({
  session,
  statusUnavailable = false,
}: LiveVideoPreviewProps) {
  const sessionId = session?.session_id ?? null;

  const recognitionActive = isRecognitionActive(
    session?.status,
  );

  const streaming = useStreamingStatus(
    sessionId,
    recognitionActive,
  );

  const snapshot =
    streaming.data?.session_id === sessionId
      ? streaming.data
      : undefined;

  const hasFrame = Boolean(snapshot?.has_frame);

  const isLive = Boolean(
    recognitionActive && snapshot?.active,
  );

  const unavailable =
    statusUnavailable ||
    (Boolean(sessionId) && streaming.isError);

  const waitingForFrame =
    !unavailable &&
    Boolean(sessionId) &&
    (
      streaming.isPending ||
      (recognitionActive && !hasFrame)
    );

  let imageSource: string | null = null;

  if (
    sessionId &&
    hasFrame &&
    !unavailable
  ) {
    imageSource = isLive
      ? streamingService.getStreamUrl(sessionId)
      : streamingService.getFrameUrl(
          sessionId,
          snapshot?.sequence ?? 0,
        );
  }

  const statusLabel = unavailable
    ? "Unavailable"
    : waitingForFrame
      ? "Waiting"
      : isLive
        ? "Live"
        : hasFrame
          ? "Last frame"
          : "Idle";

  return (
    <section className="space-y-3">
      {/* Preview header */}

      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Video className="size-4 text-muted-foreground" />

          <h3 className="text-sm font-semibold">
            Live Recognition Preview
          </h3>
        </div>

        <Badge
          variant="outline"
          className={
            isLive && !unavailable
              ? "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-900 dark:bg-emerald-950/30 dark:text-emerald-400"
              : ""
          }
        >
          {statusLabel}
        </Badge>
      </div>

      {/* Preview container */}

      <div className="overflow-hidden rounded-xl border bg-black">
        {unavailable ? (
          <div className="flex aspect-video flex-col items-center justify-center gap-3 p-4 text-center text-white">
            <AlertCircle className="size-8 text-red-400" />

            <p className="text-sm font-medium">
              Streaming status unavailable
            </p>

            <Button
              type="button"
              variant="outline"
              size="sm"
              className="bg-background text-foreground"
              disabled={
                streaming.isFetching ||
                statusUnavailable
              }
              onClick={() =>
                void streaming.refetch()
              }
            >
              <RefreshCw className="size-4" />
              Retry
            </Button>
          </div>
        ) : waitingForFrame ? (
          <div className="flex aspect-video flex-col items-center justify-center gap-3 p-4 text-center text-white">
            <LoaderCircle className="size-8 animate-spin" />

            <p className="text-sm font-medium">
              Waiting for recognition frames
            </p>

            <p className="text-xs text-zinc-400">
              The preview will appear automatically.
            </p>
          </div>
        ) : imageSource ? (
          <PreviewImage
            key={imageSource}
            src={imageSource}
            isLive={isLive}
          />
        ) : (
          <div className="flex aspect-video flex-col items-center justify-center gap-3 p-4 text-center text-white">
            <VideoOff className="size-10 text-zinc-500" />

            <p className="text-sm font-medium">
              No video preview available
            </p>

            <p className="max-w-xs text-xs text-zinc-400">
              Start recognition to view real-time
              license plate detection.
            </p>
          </div>
        )}

        {/* Preview metadata */}

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 bg-zinc-950 px-3 py-2 text-xs text-zinc-400">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span>
              {snapshot?.width && snapshot.height
                ? `${snapshot.width} × ${snapshot.height}`
                : "Resolution —"}
            </span>

            <span>
              Frame #{snapshot?.frame_number ?? 0}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span>
              Max {snapshot?.max_fps ?? "—"} FPS
            </span>

            <span>
              JPEG {snapshot?.jpeg_quality ?? "—"}
            </span>

            <span>MJPEG</span>
          </div>
        </div>
      </div>

      {/* Source information */}

      {session?.source && (
        <p className="break-all text-xs text-muted-foreground">
          Preview source: {session.source}
        </p>
      )}
    </section>
  );
}
