"use client";

import { useState } from "react";

import {
  ScanLine,
  RefreshCw,
  ImageOff,
  LoaderCircle,
} from "lucide-react";

import { useOCRResults } from "@/hooks/use-ocr";

import type {
  LiveOCRResult,
  OCRConsensusStatus,
  OCRVoteCandidate,
} from "@/types/ocr";

interface OCRResultsPanelProps {
  sessionId: string | null;
  isActive: boolean;
  statusUnavailable?: boolean;
}

const STATUS_STYLES: Record<
  OCRConsensusStatus,
  string
> = {
  pending:
    "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300",

  partial:
    "bg-amber-100 text-amber-700 dark:bg-amber-950 dark:text-amber-400",

  confirmed:
    "bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-400",
};

function formatConfidence(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatText(value: string | null) {
  return value?.trim() || "—";
}

function StatusBadge({
  status,
}: {
  status: OCRConsensusStatus;
}) {
  return (
    <span
      className={`rounded-full px-2.5 py-1 text-xs font-medium capitalize ${STATUS_STYLES[status]}`}
    >
      {status}
    </span>
  );
}

function ConfidenceBar({
  label,
  value,
}: {
  label: string;
  value: number;
}) {
  const percentage = Math.min(
    100,
    Math.max(0, value * 100),
  );

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="text-muted-foreground">
          {label}
        </span>

        <span className="font-mono font-medium">
          {formatConfidence(value)}
        </span>
      </div>

      <div
        className="h-1.5 overflow-hidden rounded-full bg-muted"
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percentage}
      >
        <div
          className={`h-full rounded-full transition-all ${
            percentage >= 80
              ? "bg-emerald-500"
              : percentage >= 60
                ? "bg-amber-500"
                : "bg-rose-500"
          }`}
          style={{ width: `${percentage}%` }}
        />
      </div>
    </div>
  );
}

function CandidateDetails({
  title,
  candidate,
}: {
  title: string;
  candidate: OCRVoteCandidate | null;
}) {
  return (
    <div className="min-w-0 rounded-lg border p-3">
      <p className="mb-2 text-xs text-muted-foreground">
        {title}
      </p>

      {candidate ? (
        <>
          <p className="break-words font-medium">
            {candidate.value}
          </p>

          <div className="mt-2 flex flex-wrap justify-between gap-2 text-xs text-muted-foreground">
            <span>
              {candidate.votes}/{candidate.total_votes} votes
            </span>

            <span>
              {formatConfidence(candidate.ratio)}
            </span>
          </div>

          <p className="mt-2 text-xs">
            {candidate.is_confirmed
              ? "Confirmed"
              : candidate.is_tied
                ? "Tied votes"
                : "Collecting evidence"}
          </p>
        </>
      ) : (
        <p className="text-sm text-muted-foreground">
          No candidate yet
        </p>
      )}
    </div>
  );
}

function ResultDetails({
  result,
}: {
  result: LiveOCRResult;
}) {
  return (
    <div className="space-y-4">
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="space-y-2">
          <p className="text-xs font-medium text-muted-foreground">
            Captured License Plate
          </p>

          <div className="flex min-h-32 items-center justify-center overflow-hidden rounded-lg bg-zinc-950 p-4">
            {result.crop_base64 ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={`data:image/jpeg;base64,${result.crop_base64}`}
                alt={`License plate crop for track ${result.track_id}`}
                className="max-h-48 max-w-full object-contain"
              />
            ) : (
              <div className="flex flex-col items-center gap-2 text-zinc-400">
                <ImageOff className="size-6" />

                <span className="text-xs">
                  Crop unavailable
                </span>
              </div>
            )}
          </div>

          <div className="flex justify-between text-xs text-muted-foreground">
            <span>
              Frame #{result.frame_number}
            </span>

            {result.crop_width > 0 && (
              <span>
                {result.crop_width} × {result.crop_height}
              </span>
            )}
          </div>
        </div>

        <div className="min-w-0 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs font-medium text-muted-foreground">
              Consensus Result
            </p>

            <StatusBadge
              status={result.consensus_status}
            />
          </div>

          <div className="rounded-lg border bg-muted/30 p-4">
            <p className="break-words text-2xl font-semibold">
              {formatText(result.confirmed_plate)}
            </p>

            <p className="mt-1 break-words text-sm text-muted-foreground">
              {formatText(result.confirmed_province)}
            </p>
          </div>

          <div className="space-y-1 text-xs">
            <p className="text-muted-foreground">
              Latest Raw OCR
            </p>

            <p className="break-words font-medium">
              {formatText(result.raw_plate)}
            </p>

            <p className="break-words">
              {formatText(result.raw_province)}
            </p>

            <p className="pt-1 text-muted-foreground">
              Validation:{" "}
              <span className="font-medium uppercase text-foreground">
                {result.validation_status ?? "unknown"}
              </span>
            </p>
          </div>
        </div>
      </div>

      <div className="space-y-3 border-t pt-4">
        <p className="text-sm font-medium">
          Recognition Confidence
        </p>

        <ConfidenceBar
          label="Plate detection"
          value={result.detection_confidence}
        />

        <ConfidenceBar
          label="Plate OCR"
          value={result.plate_confidence}
        />

        <ConfidenceBar
          label="Province OCR"
          value={result.province_confidence}
        />
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <CandidateDetails
          title="Plate consensus"
          candidate={result.plate_candidate}
        />

        <CandidateDetails
          title="Province consensus"
          candidate={result.province_candidate}
        />
      </div>

      <div className="grid grid-cols-3 gap-2 rounded-lg bg-muted/40 p-3">
        <div className="min-w-0">
          <p className="text-xs text-muted-foreground">
            Sharpness
          </p>

          <p className="mt-1 font-mono text-sm font-medium">
            {result.sharpness.toFixed(1)}
          </p>
        </div>

        <div className="min-w-0">
          <p className="text-xs text-muted-foreground">
            OCR Time
          </p>

          <p className="mt-1 font-mono text-sm font-medium">
            {result.ocr_ms.toFixed(1)} ms
          </p>
        </div>

        <div className="min-w-0">
          <p className="text-xs text-muted-foreground">
            Observations
          </p>

          <p className="mt-1 font-mono text-sm font-medium">
            {result.total_observations}
          </p>
        </div>
      </div>

      {result.consensus_reason && (
        <p className="break-words text-xs text-muted-foreground">
          Consensus:{" "}
          {result.consensus_reason.replaceAll("_", " ")}
        </p>
      )}
    </div>
  );
}

export function OCRResultsPanel({
  sessionId,
  isActive,
  statusUnavailable = false,
}: OCRResultsPanelProps) {
  const [selection, setSelection] = useState<{
    sessionId: string;
    trackId: number;
  } | null>(null);

  const query = useOCRResults(
    sessionId,
    isActive,
    !statusUnavailable,
  );

  const results =
    query.data?.session_id === sessionId
      ? query.data.results
      : [];

  const selectedResult =
    results.find(
      (result) =>
        selection?.sessionId === sessionId &&
        selection.trackId === result.track_id,
    ) ??
    results[0] ??
    null;

  return (
    <section className="min-w-0 space-y-4 rounded-xl border bg-card p-4 text-card-foreground shadow-sm">
      <header className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          <ScanLine className="mt-0.5 size-5 text-muted-foreground" />

          <div>
            <h3 className="font-semibold">
              Live OCR Results
            </h3>

            <p className="mt-1 text-xs text-muted-foreground">
              Latest OCR attempt and consensus per track
            </p>
          </div>
        </div>

        <button
          type="button"
          aria-label="Refresh OCR results"
          disabled={
            !sessionId ||
            statusUnavailable ||
            query.isFetching
          }
          onClick={() => void query.refetch()}
          className="rounded-md border p-2 transition-colors hover:bg-muted disabled:opacity-40"
        >
          <RefreshCw
            className={`size-4 ${
              query.isFetching ? "animate-spin" : ""
            }`}
          />
        </button>
      </header>

      {statusUnavailable ? (
        <p className="rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
          Recognition service unavailable
        </p>
      ) : !sessionId ? (
        <div className="flex flex-col items-center gap-3 rounded-lg border border-dashed p-8 text-center">
          <ScanLine className="size-8 text-muted-foreground" />

          <p className="text-sm text-muted-foreground">
            Start recognition to inspect OCR results.
          </p>
        </div>
      ) : query.isPending ? (
        <div className="flex items-center justify-center gap-2 p-8 text-sm text-muted-foreground">
          <LoaderCircle className="size-4 animate-spin" />
          Loading OCR results...
        </div>
      ) : query.isError ? (
        <div className="space-y-2 rounded-lg border border-destructive/30 p-4">
          <p className="text-sm text-destructive">
            Unable to load OCR results.
          </p>

          <button
            type="button"
            onClick={() => void query.refetch()}
            className="text-sm underline"
          >
            Retry
          </button>
        </div>
      ) : !selectedResult ? (
        <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
          {isActive
            ? "Waiting for license plate recognition..."
            : "No OCR results in this session."}
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <label
              htmlFor="ocr-track-selector"
              className="text-sm font-medium"
            >
              Track ({results.length})
            </label>

            <select
              id="ocr-track-selector"
              value={selectedResult.track_id}
              onChange={(event) => {
                if (sessionId) {
                  setSelection({
                    sessionId,
                    trackId: Number(event.target.value),
                  });
                }
              }}
              className="max-w-full rounded-md border bg-background px-3 py-2 text-sm"
            >
              {results.map((result) => (
                <option
                  key={result.track_id}
                  value={result.track_id}
                >
                  Track #{result.track_id} —{" "}
                  {result.consensus_status}
                </option>
              ))}
            </select>
          </div>

          <ResultDetails result={selectedResult} />
        </>
      )}
    </section>
  );
}
