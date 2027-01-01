
"use client";

import {
  Info,
  LoaderCircle,
  Play,
  Square,
} from "lucide-react";

import { Button } from "@/components/ui/button";

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

import type {
  RecognitionDirection,
} from "@/types/recognition";

interface RecognitionControlsProps {
  direction: RecognitionDirection;
  frameInterval: number;
  publish: boolean;

  onDirectionChange: (
    direction: RecognitionDirection,
  ) => void;

  onFrameIntervalChange: (
    interval: number,
  ) => void;

  onPublishChange: (
    publish: boolean,
  ) => void;

  onStart: () => void;
  onStop: () => void;

  settingsDisabled: boolean;
  canStart: boolean;
  canStop: boolean;

  isStarting: boolean;
  isStopping: boolean;
}

const FRAME_INTERVALS = [
  { value: 1, label: "Every frame" },
  { value: 3, label: "Every 3 frames" },
  { value: 5, label: "Every 5 frames" },
  { value: 10, label: "Every 10 frames" },
];

export function RecognitionControls({
  direction,
  frameInterval,
  publish,
  onDirectionChange,
  onFrameIntervalChange,
  onPublishChange,
  onStart,
  onStop,
  settingsDisabled,
  canStart,
  canStop,
  isStarting,
  isStopping,
}: RecognitionControlsProps) {
  return (
    <section className="space-y-4 border-t pt-5">
      <div>
        <h3 className="font-semibold">
          Recognition Settings
        </h3>

        <p className="mt-1 text-xs text-muted-foreground">
          Configure how the recognition engine
          processes the selected source.
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2">
        <div className="space-y-2">
          <label
            htmlFor="recognition-direction"
            className="text-sm font-medium"
          >
            Camera direction
          </label>

          <Select
            value={direction}
            disabled={settingsDisabled}
            onValueChange={(value) => {
              if (
                value === "entry" ||
                value === "exit"
              ) {
                onDirectionChange(value);
              }
            }}
          >
            <SelectTrigger
              id="recognition-direction"
              className="w-full"
            >
              <SelectValue>
                {direction === "entry"
                  ? "Entry"
                  : "Exit"}
              </SelectValue>
            </SelectTrigger>

            <SelectContent>
              <SelectItem value="entry">
                Entry
              </SelectItem>

              <SelectItem value="exit">
                Exit
              </SelectItem>
            </SelectContent>
          </Select>
        </div>

        <div className="space-y-2">
          <label
            htmlFor="recognition-frame-interval"
            className="text-sm font-medium"
          >
            OCR frame interval
          </label>

          <Select
            value={String(frameInterval)}
            disabled={settingsDisabled}
            onValueChange={(value) => {
              if (typeof value !== "string") {
                return;
              }

              const interval = Number(value);

              if (
                FRAME_INTERVALS.some(
                  (item) =>
                    item.value === interval,
                )
              ) {
                onFrameIntervalChange(interval);
              }
            }}
          >
            <SelectTrigger
              id="recognition-frame-interval"
              className="w-full"
            >
              <SelectValue>
                {FRAME_INTERVALS.find(
                  (item) =>
                    item.value === frameInterval,
                )?.label ??
                  `Every ${frameInterval} frames`}
              </SelectValue>
            </SelectTrigger>

            <SelectContent>
              {FRAME_INTERVALS.map((item) => (
                <SelectItem
                  key={item.value}
                  value={String(item.value)}
                >
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>

      <label className="flex cursor-pointer items-start gap-3 rounded-xl border p-4">
        <input
          type="checkbox"
          checked={publish}
          disabled={settingsDisabled}
          onChange={(event) =>
            onPublishChange(event.target.checked)
          }
          className="mt-1 size-4 shrink-0 accent-primary"
        />

        <div className="space-y-1">
          <p className="text-sm font-medium">
            Publish recognition events
          </p>

          <p className="text-xs text-muted-foreground">
            Automatically create or update
            parking records when a license
            plate is confirmed.
          </p>
        </div>
      </label>

      <div className="flex items-start gap-2 rounded-lg bg-muted/50 p-3 text-xs text-muted-foreground">
        <Info className="mt-0.5 size-4 shrink-0" />

        <span>
          {publish
            ? "Publish mode is enabled. Confirmed recognition events may modify parking records."
            : "Test mode is enabled. Recognition will run without modifying parking records."}
        </span>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <Button
          type="button"
          className="h-10"
          disabled={!canStart}
          onClick={onStart}
        >
          {isStarting ? (
            <LoaderCircle className="size-4 animate-spin" />
          ) : (
            <Play className="size-4" />
          )}

          {isStarting
            ? "Starting..."
            : "Start Recognition"}
        </Button>

        <Button
          type="button"
          variant="outline"
          className="h-10"
          disabled={!canStop}
          onClick={onStop}
        >
          {isStopping ? (
            <LoaderCircle className="size-4 animate-spin" />
          ) : (
            <Square className="size-4" />
          )}

          {isStopping
            ? "Stopping..."
            : "Stop Recognition"}
        </Button>
      </div>
    </section>
  );
}
