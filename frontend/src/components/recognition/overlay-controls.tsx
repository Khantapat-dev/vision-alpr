
"use client";

import { useRef, useState } from "react";

import {
  Activity,
  AlertCircle,
  ChartNoAxesColumn,
  Hash,
  Info,
  LoaderCircle,
  RefreshCw,
  RotateCcw,
  ScanLine,
} from "lucide-react";

import { Button } from "@/components/ui/button";

import {
  useOverlayOptions,
  useUpdateOverlay,
  useResetOverlay,
} from "@/hooks/use-overlay";

import type { OverlayOptions } from "@/types/overlay";

type OverlayElementKey = Exclude<
  keyof OverlayOptions,
  "enabled"
>;

const OVERLAY_ELEMENTS = [
  {
    key: "show_bounding_box",
    label: "Bounding box",
    description: "Plate detection area",
    icon: ScanLine,
  },
  {
    key: "show_track_id",
    label: "Track ID",
    description: "Object tracking identifier",
    icon: Hash,
  },
  {
    key: "show_confidence",
    label: "Confidence",
    description: "Detection confidence",
    icon: ChartNoAxesColumn,
  },
  {
    key: "show_status",
    label: "Recognition status",
    description: "Consensus state",
    icon: Activity,
  },
] as const;

export function OverlayControls() {
  const overlay = useOverlayOptions();
  const updateOverlay = useUpdateOverlay();
  const resetOverlay = useResetOverlay();

  const mutationLock = useRef(false);

  const [error, setError] = useState<string | null>(
    null,
  );

  const options = overlay.data;

  const isMutating =
    updateOverlay.isPending ||
    resetOverlay.isPending;

  const controlsDisabled =
    overlay.isPending ||
    overlay.isError ||
    overlay.isFetching ||
    isMutating ||
    !options;

  async function handleChange(
    key: keyof OverlayOptions,
    value: boolean,
  ) {
    if (
      controlsDisabled ||
      !options ||
      mutationLock.current
    ) {
      return;
    }

    mutationLock.current = true;
    setError(null);

    try {
      await updateOverlay.mutateAsync({
        ...options,
        [key]: value,
      });
    } catch (error) {
      setError(
        error instanceof Error
          ? error.message
          : "Unable to update overlay settings.",
      );
    } finally {
      mutationLock.current = false;
    }
  }

  async function handleReset() {
    if (
      controlsDisabled ||
      mutationLock.current
    ) {
      return;
    }

    mutationLock.current = true;
    setError(null);

    try {
      await resetOverlay.mutateAsync();
    } catch (error) {
      setError(
        error instanceof Error
          ? error.message
          : "Unable to reset overlay settings.",
      );
    } finally {
      mutationLock.current = false;
    }
  }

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
              Detection Overlay
            </h3>

            <p className="text-xs text-muted-foreground">
              Customize recognition visualization
            </p>
          </div>
        </div>

        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={controlsDisabled}
          onClick={() => void handleReset()}
        >
          {resetOverlay.isPending ? (
            <LoaderCircle className="size-4 animate-spin" />
          ) : (
            <RotateCcw className="size-4" />
          )}

          Reset
        </Button>
      </div>

      {/* Loading state */}

      {overlay.isPending && (
        <div className="flex min-h-32 items-center justify-center gap-2 text-sm text-muted-foreground">
          <LoaderCircle className="size-4 animate-spin" />

          Loading overlay settings...
        </div>
      )}

      {/* Query error */}

      {overlay.isError && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-destructive/30 p-3 text-sm text-destructive"
        >
          <div className="flex min-w-0 items-center gap-2">
            <AlertCircle className="size-4 shrink-0" />

            <span className="break-words">
              {overlay.error.message}
            </span>
          </div>

          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={
              overlay.isFetching || isMutating
            }
            onClick={() => void overlay.refetch()}
          >
            <RefreshCw className="size-4" />
            Retry
          </Button>
        </div>
      )}

      {/* Overlay configuration */}

      {options && (
        <>
          {/* Master toggle */}

          <label
            className={`flex items-center justify-between gap-4 rounded-lg border p-4 ${
              controlsDisabled
                ? "cursor-not-allowed opacity-60"
                : "cursor-pointer"
            }`}
          >
            <div className="space-y-1">
              <p className="text-sm font-medium">
                Enable overlay
              </p>

              <p className="text-xs text-muted-foreground">
                Display detection information on video
              </p>
            </div>

            <span className="relative inline-flex shrink-0">
              <input
                type="checkbox"
                role="switch"
                className="peer sr-only"
                checked={options.enabled}
                disabled={controlsDisabled}
                onChange={(event) =>
                  void handleChange(
                    "enabled",
                    event.target.checked,
                  )
                }
              />

              <span
                aria-hidden="true"
                className="h-6 w-11 rounded-full bg-muted-foreground/30 transition-colors peer-checked:bg-primary peer-focus-visible:ring-2 peer-focus-visible:ring-ring peer-focus-visible:ring-offset-2 peer-disabled:opacity-50"
              />

              <span
                aria-hidden="true"
                className="pointer-events-none absolute left-1 top-1 size-4 rounded-full bg-white shadow-sm transition-transform peer-checked:translate-x-5"
              />
            </span>
          </label>

          {/* Individual overlay elements */}

          <div className="grid gap-3 sm:grid-cols-2">
            {OVERLAY_ELEMENTS.map((element) => {
              const Icon = element.icon;

              const key: OverlayElementKey =
                element.key;

              const disabled =
                controlsDisabled ||
                !options.enabled;

              return (
                <label
                  key={key}
                  className={`flex flex-col gap-3 rounded-lg border p-3 transition-colors ${
                    disabled
                      ? "cursor-not-allowed opacity-50"
                      : "cursor-pointer hover:bg-muted/40"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <Icon className="size-4 text-muted-foreground" />

                    <input
                      type="checkbox"
                      className="size-4 cursor-pointer accent-primary disabled:cursor-not-allowed"
                      checked={options[key]}
                      disabled={disabled}
                      onChange={(event) =>
                        void handleChange(
                          key,
                          event.target.checked,
                        )
                      }
                    />
                  </div>

                  <div className="space-y-1">
                    <p className="text-sm font-medium">
                      {element.label}
                    </p>

                    <p className="text-xs text-muted-foreground">
                      {element.description}
                    </p>
                  </div>
                </label>
              );
            })}
          </div>

          {/* Saving status */}

          {isMutating && (
            <div
              role="status"
              className="flex items-center gap-2 text-xs text-muted-foreground"
            >
              <LoaderCircle className="size-3.5 animate-spin" />

              Applying overlay settings...
            </div>
          )}
        </>
      )}

      {/* Mutation error */}

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/5 p-3 text-sm text-destructive"
        >
          <AlertCircle className="mt-0.5 size-4 shrink-0" />

          <span className="min-w-0 break-words">
            {error}
          </span>
        </div>
      )}

      {/* Recognition status legend */}

      <div className="space-y-2 border-t pt-3">
        <p className="text-xs font-medium text-muted-foreground">
          Recognition status colors
        </p>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs">
          <div className="flex items-center gap-2">
            <span className="size-2.5 rounded-full bg-[#ffff00]" />
            Pending
          </div>

          <div className="flex items-center gap-2">
            <span className="size-2.5 rounded-full bg-[#ffa500]" />
            Partial
          </div>

          <div className="flex items-center gap-2">
            <span className="size-2.5 rounded-full bg-[#00ff00]" />
            Confirmed
          </div>
        </div>
      </div>

      {/* Information */}

      <div className="flex items-start gap-2 rounded-lg bg-muted/50 p-3 text-xs text-muted-foreground">
        <Info className="mt-0.5 size-4 shrink-0" />

        <p>
          Changing overlay settings does not affect
          AI detection, tracking or OCR. Changes
          apply to subsequent video frames.
        </p>
      </div>
    </section>
  );
}
