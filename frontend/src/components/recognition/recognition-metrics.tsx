
"use client";

import {
  CheckCircle2,
  Clock,
  Film,
  Gauge,
  ScanLine,
  Timer,
} from "lucide-react";

import type {
  RecognitionSession,
} from "@/types/recognition";

interface RecognitionMetricsProps {
  session?: RecognitionSession;
}

function formatElapsedTime(seconds: number) {
  const minutes = Math.floor(seconds / 60);

  const remainingSeconds = Math.floor(
    seconds % 60,
  );

  if (minutes === 0) {
    return `${seconds.toFixed(1)}s`;
  }

  return `${minutes}m ${remainingSeconds}s`;
}

export function RecognitionMetrics({
  session,
}: RecognitionMetricsProps) {
  const metrics = session?.metrics;

  const items = [
    {
      label: "Processed frames",
      value: metrics?.processed_frames ?? 0,
      icon: Film,
      description: "Total processed video frames",
    },
    {
      label: "Actual FPS",
      value: (
        metrics?.actual_fps ?? 0
      ).toFixed(2),
      icon: Gauge,
      description: `Source: ${(
        metrics?.source_fps ?? 0
      ).toFixed(2)} FPS`,
    },
    {
      label: "Processing time",
      value: `${(
        metrics?.processing_ms ?? 0
      ).toFixed(2)} ms`,
      icon: Timer,
      description: "Latest frame processing time",
    },
    {
      label: "Tracked plates",
      value: metrics?.tracked_plates ?? 0,
      icon: ScanLine,
      description: "Currently tracked plates",
    },
    {
      label: "Confirmed plates",
      value: metrics?.confirmed_tracks ?? 0,
      icon: CheckCircle2,
      description: "Confirmed recognition tracks",
    },
    {
      label: "Elapsed time",
      value: formatElapsedTime(
        metrics?.elapsed_seconds ?? 0,
      ),
      icon: Clock,
      description: "Total processing duration",
    },
  ];

  return (
    <section className="space-y-4 border-t pt-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="font-semibold">
            Recognition Metrics
          </h3>

          <p className="mt-1 text-xs text-muted-foreground">
            Recognition engine performance
            and statistics.
          </p>
        </div>

        {session?.status === "running" && (
          <div className="flex items-center gap-2 text-xs text-emerald-600">
            <span className="size-2 animate-pulse rounded-full bg-emerald-500" />

            Processing
          </div>
        )}
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-3">
        {items.map((item) => {
          const Icon = item.icon;

          return (
            <div
              key={item.label}
              className="min-w-0 space-y-3 rounded-xl border p-4"
            >
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs text-muted-foreground sm:text-sm">
                  {item.label}
                </p>

                <Icon className="size-4 shrink-0 text-muted-foreground" />
              </div>

              <p className="text-xl font-semibold tabular-nums sm:text-2xl">
                {item.value}
              </p>

              <p className="text-xs text-muted-foreground">
                {item.description}
              </p>
            </div>
          );
        })}
      </div>

      <div className="grid grid-cols-3 divide-x rounded-xl border bg-muted/30 p-4">
        <div className="px-2 text-center">
          <p className="text-xs text-muted-foreground">
            Total events
          </p>

          <p className="mt-2 text-xl font-semibold tabular-nums">
            {metrics?.total_events ?? 0}
          </p>
        </div>

        <div className="px-2 text-center">
          <p className="text-xs text-muted-foreground">
            Published
          </p>

          <p className="mt-2 text-xl font-semibold tabular-nums text-emerald-600">
            {metrics?.published_events ?? 0}
          </p>
        </div>

        <div className="px-2 text-center">
          <p className="text-xs text-muted-foreground">
            Failed
          </p>

          <p
            className={
              (metrics?.failed_events ?? 0) > 0
                ? "mt-2 text-xl font-semibold tabular-nums text-destructive"
                : "mt-2 text-xl font-semibold tabular-nums"
            }
          >
            {metrics?.failed_events ?? 0}
          </p>
        </div>
      </div>
    </section>
  );
}
