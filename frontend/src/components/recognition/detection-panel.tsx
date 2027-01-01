
"use client";

import { useEffect } from "react";

import {
  AlertCircle,
  CheckCircle2,
  Info,
  LoaderCircle,
  Minus,
  RefreshCw,
  ScanLine,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

import { useDetectionSnapshot } from "@/hooks/use-detection";

import type {
  DetectionMetadata,
  DetectionStatus,
} from "@/types/detection";

type DetectionPanelProps = {
  sessionId: string | null;
  isActive: boolean;
  hasFrame: boolean;
  statusUnavailable?: boolean;
};

const STATUS_CONFIG: Record<
  DetectionStatus,
  {
    label: string;
    className: string;
    dotClassName: string;
  }
> = {
  pending: {
    label: "Pending",
    className:
      "border-yellow-500/20 bg-yellow-500/10 text-yellow-600 dark:text-yellow-400",
    dotClassName: "bg-yellow-500",
  },

  partial: {
    label: "Partial",
    className:
      "border-orange-500/20 bg-orange-500/10 text-orange-600 dark:text-orange-400",
    dotClassName: "bg-orange-500",
  },

  confirmed: {
    label: "Confirmed",
    className:
      "border-green-500/20 bg-green-500/10 text-green-600 dark:text-green-400",
    dotClassName: "bg-green-500",
  },
};

const numberFormatter = new Intl.NumberFormat(
  "en-US",
  {
    maximumFractionDigits: 2,
  },
);

function DetectionStatusBadge({
  status,
}: {
  status: DetectionStatus;
}) {
  const config = STATUS_CONFIG[status];

  return (
    <Badge
      variant="outline"
      className={`gap-1.5 ${config.className}`}
    >
      <span
        className={`size-1.5 rounded-full ${config.dotClassName}`}
      />

      {config.label}
    </Badge>
  );
}

function DetectionSummary({
  detections,
}: {
  detections: DetectionMetadata[];
}) {
  const confirmed = detections.filter(
    (detection) =>
      detection.status === "confirmed",
  ).length;

  const ocrExecuted = detections.filter(
    (detection) => detection.ocr_executed,
  ).length;

  const metrics = [
    {
      label: "Detected",
      value: detections.length,
      className: "",
    },
    {
      label: "Confirmed",
      value: confirmed,
      className:
        "text-green-600 dark:text-green-400",
    },
    {
      label: "OCR executed",
      value: ocrExecuted,
      className: "",
    },
  ];

  return (
    <div className="grid grid-cols-3 gap-2 sm:gap-3">
      {metrics.map((metric) => (
        <div
          key={metric.label}
          className="min-w-0 space-y-2 rounded-lg border p-3"
        >
          <p className="text-xs text-muted-foreground">
            {metric.label}
          </p>

          <p
            className={`text-2xl font-semibold tabular-nums ${metric.className}`}
          >
            {metric.value}
          </p>
        </div>
      ))}
    </div>
  );
}

function DetectionTable({
  detections,
}: {
  detections: DetectionMetadata[];
}) {
  const sortedDetections = [...detections].sort(
    (a, b) => a.track_id - b.track_id,
  );

  return (
    <div className="overflow-x-auto rounded-lg border">
      <table className="w-full min-w-[520px] text-left text-sm">
        <thead className="border-b bg-muted/50">
          <tr className="text-xs text-muted-foreground">
            <th
              scope="col"
              className="px-3 py-3 font-medium"
            >
              Track ID
            </th>

            <th
              scope="col"
              className="px-3 py-3 font-medium"
            >
              Confidence
            </th>

            <th
              scope="col"
              className="px-3 py-3 font-medium"
            >
              Sharpness
            </th>

            <th
              scope="col"
              className="px-3 py-3 font-medium"
            >
              Status
            </th>

            <th
              scope="col"
              className="px-3 py-3 text-center font-medium"
            >
              OCR
            </th>
          </tr>
        </thead>

        <tbody className="divide-y">
          {sortedDetections.map((detection) => {
            const confidence =
              detection.confidence * 100;

            return (
              <tr
                key={detection.track_id}
                className="transition-colors hover:bg-muted/30"
              >
                <td className="whitespace-nowrap px-3 py-3 font-medium tabular-nums">
                  #{detection.track_id}
                </td>

                <td className="min-w-28 px-3 py-3">
                  <div className="space-y-1.5">
                    <p className="text-xs font-medium tabular-nums">
                      {confidence.toFixed(1)}%
                    </p>

                    <div
                      role="progressbar"
                      aria-label="Detection confidence"
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={confidence}
                      className="h-1.5 overflow-hidden rounded-full bg-muted"
                    >
                      <div
                        className="h-full rounded-full bg-primary transition-[width]"
                        style={{
                          width: `${confidence}%`,
                        }}
                      />
                    </div>
                  </div>
                </td>

                <td className="whitespace-nowrap px-3 py-3 text-xs tabular-nums">
                  {numberFormatter.format(
                    detection.sharpness,
                  )}
                </td>

                <td className="whitespace-nowrap px-3 py-3">
                  <DetectionStatusBadge
                    status={detection.status}
                  />
                </td>

                <td className="px-3 py-3">
                  <div className="flex justify-center">
                    {detection.ocr_executed ? (
                      <CheckCircle2
                        className="size-4 text-green-600 dark:text-green-400"
                        aria-label="OCR executed"
                      />
                    ) : (
                      <Minus
                        className="size-4 text-muted-foreground"
                        aria-label="OCR not executed"
                      />
                    )}
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function DetectionPanel({
  sessionId,
  isActive,
  hasFrame,
  statusUnavailable = false,
}: DetectionPanelProps) {
  const detection = useDetectionSnapshot(
    sessionId,
    isActive,
    hasFrame && !statusUnavailable,
  );

  const { refetch } = detection;

  // Fetch the final snapshot when recognition
  // reaches a terminal state.
  useEffect(() => {
    if (
      sessionId &&
      hasFrame &&
      !isActive &&
      !statusUnavailable
    ) {
      void refetch();
    }
  }, [
    sessionId,
    hasFrame,
    isActive,
    statusUnavailable,
    refetch,
  ]);

  const snapshot =
    sessionId &&
    hasFrame &&
    detection.data?.session_id === sessionId
      ? detection.data
      : undefined;

  const isUnavailable =
    statusUnavailable || detection.isError;

  const isWaiting =
    Boolean(sessionId) &&
    isActive &&
    (!hasFrame ||
      (!snapshot && detection.isPending));

  const statusLabel = isUnavailable
    ? "Unavailable"
    : isWaiting
      ? "Waiting"
      : snapshot
        ? isActive
          ? "Live"
          : "Last frame"
        : "Idle";

  return (
    <section className="space-y-4 rounded-xl border p-4">
      {/* Header */}

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-muted">
            <ScanLine className="size-5" />
          </div>

          <div className="space-y-1">
            <h3 className="text-sm font-semibold">
              Live Detections
            </h3>

            <p className="text-xs text-muted-foreground">
              Latest detection snapshot
            </p>
          </div>
        </div>

        <Badge
          variant="outline"
          className={
            isActive &&
            snapshot &&
            !isUnavailable
              ? "border-green-500/20 bg-green-500/10 text-green-600 dark:text-green-400"
              : ""
          }
        >
          {isActive &&
            snapshot &&
            !isUnavailable && (
              <span className="mr-1 size-1.5 animate-pulse rounded-full bg-green-500" />
            )}

          {statusLabel}
        </Badge>
      </div>

      {/* Error state */}

      {isUnavailable ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-destructive/30 p-3 text-sm text-destructive"
        >
          <div className="flex min-w-0 items-center gap-2">
            <AlertCircle className="size-4 shrink-0" />

            <span className="break-words">
              {statusUnavailable
                ? "Recognition status is unavailable."
                : detection.error?.message ||
                  "Unable to load detection metadata."}
            </span>
          </div>

          {!statusUnavailable && (
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={
                detection.isFetching ||
                !sessionId ||
                !hasFrame
              }
              onClick={() => void refetch()}
            >
              <RefreshCw className="size-4" />
              Retry
            </Button>
          )}
        </div>
      ) : isWaiting ? (
        /* Waiting for first snapshot */

        <div className="flex min-h-36 flex-col items-center justify-center gap-3 rounded-lg border border-dashed p-4 text-center">
          <LoaderCircle className="size-6 animate-spin text-muted-foreground" />

          <div className="space-y-1">
            <p className="text-sm font-medium">
              Waiting for detections
            </p>

            <p className="text-xs text-muted-foreground">
              Detection metadata will appear when
              the first snapshot is available.
            </p>
          </div>
        </div>
      ) : snapshot ? (
        /* Snapshot content */

        <>
          <DetectionSummary
            detections={snapshot.detections}
          />

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
            <span className="tabular-nums">
              Frame #
              {numberFormatter.format(
                snapshot.frame_number,
              )}
            </span>

            <span className="tabular-nums">
              {snapshot.width} × {snapshot.height}
            </span>
          </div>

          {snapshot.detections.length > 0 ? (
            <DetectionTable
              detections={snapshot.detections}
            />
          ) : (
            <div className="flex min-h-28 flex-col items-center justify-center gap-2 rounded-lg border border-dashed p-4 text-center">
              <ScanLine className="size-6 text-muted-foreground" />

              <p className="text-sm font-medium">
                No plates detected
              </p>

              <p className="text-xs text-muted-foreground">
                No plate detections in this
                snapshot.
              </p>
            </div>
          )}
        </>
      ) : detection.isFetching ? (
        /* Loading final snapshot */

        <div className="flex min-h-28 items-center justify-center gap-2 text-sm text-muted-foreground">
          <LoaderCircle className="size-4 animate-spin" />

          Loading detection snapshot...
        </div>
      ) : (
        /* Idle state */

        <div className="flex min-h-36 flex-col items-center justify-center gap-3 rounded-lg border border-dashed p-4 text-center">
          <ScanLine className="size-7 text-muted-foreground" />

          <div className="space-y-1">
            <p className="text-sm font-medium">
              No detection data
            </p>

            <p className="text-xs text-muted-foreground">
              Start recognition to view detected
              license plates.
            </p>
          </div>
        </div>
      )}

      {/* Information */}

      <div className="flex items-start gap-2 rounded-lg bg-muted/50 p-3 text-xs text-muted-foreground">
        <Info className="mt-0.5 size-4 shrink-0" />

        <p>
          Metrics describe the latest detection
          snapshot, not cumulative session totals.
          Detection metadata is updated independently
          of the video stream.
        </p>
      </div>
    </section>
  );
}
