"use client";

import { useState } from "react";

import {
  AlertCircle,
  CheckCircle2,
  FileVideo,
  LoaderCircle,
  RefreshCw,
  ScanLine,
  Webcam,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";

import { useVideos, useUploadVideo, useDeleteVideo } from "@/hooks/use-videos";

import {
  useRecognitionStatus,
  useStartRecognition,
  useStopRecognition,
} from "@/hooks/use-recognition";

import {
  isRecognitionActive,
  type RecognitionDirection,
  type RecognitionSourceType,
} from "@/types/recognition";

import { VideoSelector } from "./video-selector";
import { VideoUploadButton } from "./video-upload-button";
import { VideoDetails } from "./video-details";
import { RecognitionControls } from "./recognition-controls";
import { RecognitionMetrics } from "./recognition-metrics";
import { RecognitionVisualization } from "./recognition-visualization";

const SUPPORTED_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv"];

const CAMERA_INDEXES = ["0", "1", "2", "3"];

export function RecognitionPanel() {
  const [selectedFilename, setSelectedFilename] = useState("");

  const [sourceType, setSourceType] =
    useState<RecognitionSourceType | null>(null);

  const [cameraIndex, setCameraIndex] =
    useState<string | null>(null);

  const [direction, setDirection] = useState<RecognitionDirection>("entry");

  const [frameInterval, setFrameInterval] = useState(5);

  const [publish, setPublish] = useState(false);

  const [feedback, setFeedback] = useState<{
    type: "success" | "error";
    message: string;
  } | null>(null);

  // Video queries and mutations

  const videos = useVideos();
  const uploadVideo = useUploadVideo();
  const deleteVideo = useDeleteVideo();

  // Recognition queries and mutations

  const recognition = useRecognitionStatus();
  const startRecognition = useStartRecognition();
  const stopRecognition = useStopRecognition();

  // Derived state

  const items = videos.data?.items ?? [];
  const session = recognition.data;

  const isActive = isRecognitionActive(session?.status);

  const isStarting =
    startRecognition.isPending || session?.status === "starting";

  const isStopping =
    stopRecognition.isPending || session?.status === "stopping";

  const isVideoMutating = uploadVideo.isPending || deleteVideo.isPending;

  const isControlMutating =
    startRecognition.isPending || stopRecognition.isPending;

  const isMutating = isVideoMutating || isControlMutating;

  const statusUnavailable =
    recognition.isPending || recognition.isError || !session;

  const displayedSourceType: RecognitionSourceType =
    isActive
      ? (session?.source_type ?? sourceType ?? "video")
      : (sourceType ?? session?.source_type ?? "video");

  const sessionCameraIndex =
    session?.source_type === "webcam" &&
    session.source !== null &&
    CAMERA_INDEXES.includes(session.source)
      ? session.source
      : null;

  const displayedCameraIndex = isActive
    ? (sessionCameraIndex ?? cameraIndex ?? "0")
    : (cameraIndex ?? sessionCameraIndex ?? "0");

  const activeVideo =
    isActive && session?.source_type === "video"
      ? items.find((video) => video.filename === session.source)
      : undefined;

  const selectedVideo = isActive
    ? activeVideo
    : (items.find((video) => video.filename === selectedFilename) ?? items[0]);

  const currentFilename = selectedVideo?.filename ?? "";

  const isActiveSource = isActive && session?.source === currentFilename;

  const settingsDisabled = isActive || isMutating || statusUnavailable;

  const canStart =
    !settingsDisabled &&
    (displayedSourceType === "webcam"
      ? CAMERA_INDEXES.includes(displayedCameraIndex)
      : Boolean(selectedVideo) &&
        !videos.isError &&
        !videos.isPending);

  const canStop =
    !statusUnavailable &&
    !isControlMutating &&
    (session?.status === "starting" || session?.status === "running");

  // Display the actual session settings
  // while recognition is active.

  const displayedDirection = isActive
    ? (session?.direction ?? direction)
    : direction;

  const displayedFrameInterval = isActive
    ? (session?.frame_interval ?? frameInterval)
    : frameInterval;

  const displayedPublish = isActive ? (session?.publish ?? publish) : publish;

  function handleSourceTypeChange(
    nextSource: RecognitionSourceType,
  ) {
    if (settingsDisabled) {
      return;
    }

    setSourceType(nextSource);
    setFeedback(null);
  }

  function handleCameraChange(index: string) {
    if (
      settingsDisabled ||
      !CAMERA_INDEXES.includes(index)
    ) {
      return;
    }

    setCameraIndex(index);
    setFeedback(null);
  }

  // Video handlers

  function handleSelect(filename: string) {
    setSelectedFilename(filename);
    setFeedback(null);
  }

  async function handleUpload(file: File) {
    if (isActive || isMutating) {
      return;
    }

    setFeedback(null);

    const extension = "." + file.name.split(".").pop()?.toLowerCase();

    if (!SUPPORTED_EXTENSIONS.includes(extension)) {
      setFeedback({
        type: "error",
        message:
          "Unsupported video format. Please select an MP4, AVI, MOV or MKV file.",
      });

      return;
    }

    if (file.size === 0) {
      setFeedback({
        type: "error",
        message: "The selected video is empty.",
      });

      return;
    }

    try {
      const response = await uploadVideo.mutateAsync(file);

      setSelectedFilename(response.video.filename);

      setFeedback({
        type: "success",
        message: "Video uploaded successfully.",
      });
    } catch (error) {
      setFeedback({
        type: "error",
        message:
          error instanceof Error ? error.message : "Unable to upload video.",
      });
    }
  }

  async function handleDelete() {
    if (
      !selectedVideo ||
      !selectedVideo.is_uploaded ||
      isActive ||
      isMutating ||
      statusUnavailable ||
      videos.isError
    ) {
      return;
    }

    const confirmed = window.confirm(
      `Delete "${selectedVideo.display_name}"? This action cannot be undone.`,
    );

    if (!confirmed) {
      return;
    }

    setFeedback(null);

    try {
      await deleteVideo.mutateAsync(selectedVideo.filename);

      setSelectedFilename("");

      setFeedback({
        type: "success",
        message: "Video deleted successfully.",
      });
    } catch (error) {
      setFeedback({
        type: "error",
        message:
          error instanceof Error ? error.message : "Unable to delete video.",
      });
    }
  }

  // Recognition handlers

  async function handleStart() {
    const source =
      displayedSourceType === "webcam"
        ? displayedCameraIndex
        : currentFilename;

    if (!canStart || !source) {
      return;
    }

    setFeedback(null);

    if (publish) {
      const confirmed = window.confirm(
        "Publish mode is enabled. Recognition may create or update parking records. Continue?",
      );

      if (!confirmed) {
        return;
      }
    }

    try {
      const response = await startRecognition.mutateAsync({
        source_type: displayedSourceType,
        source,
        direction,
        frame_interval: frameInterval,
        publish,
      });

      setSourceType(displayedSourceType);

      if (displayedSourceType === "video") {
        setSelectedFilename(source);
      } else {
        setCameraIndex(source);
      }

      setFeedback({
        type: "success",
        message: response.message,
      });
    } catch (error) {
      setFeedback({
        type: "error",
        message:
          error instanceof Error
            ? error.message
            : "Unable to start recognition.",
      });
    }
  }

  async function handleStop() {
    if (!canStop) {
      return;
    }

    setFeedback(null);

    try {
      const response = await stopRecognition.mutateAsync();

      setFeedback({
        type: "success",
        message: response.message,
      });
    } catch (error) {
      setFeedback({
        type: "error",
        message:
          error instanceof Error
            ? error.message
            : "Unable to stop recognition.",
      });
    }
  }

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-primary text-primary-foreground">
              <ScanLine className="size-5" />
            </div>

            <div className="space-y-1">
              <CardTitle className="text-lg">Recognition Control</CardTitle>

              <CardDescription>
                Configure and manage recognition sources
              </CardDescription>
            </div>
          </div>

          <Badge
            variant="outline"
            className={
              session?.status === "running" && !statusUnavailable
                ? "capitalize border-emerald-200 bg-emerald-50 text-emerald-700"
                : "capitalize"
            }
          >
            {recognition.isError
              ? "Unavailable"
              : (session?.status ?? "Connecting")}
          </Badge>
        </div>
      </CardHeader>

      <CardContent className="space-y-5">
        {/* Source type */}

        <div className="space-y-2">
          <p className="text-sm font-medium">
            Source type
          </p>

          <div className="grid gap-3 sm:grid-cols-2">
            <button
              type="button"
              aria-pressed={displayedSourceType === "video"}
              disabled={settingsDisabled}
              onClick={() => handleSourceTypeChange("video")}
              className={`rounded-xl border p-4 text-left transition-colors disabled:cursor-not-allowed ${
                displayedSourceType === "video"
                  ? "border-primary/40 bg-primary/5"
                  : "hover:bg-muted/50"
              }`}
            >
              <div className="flex items-center gap-2">
                <FileVideo className="size-5" />

                <span className="font-medium">
                  Video File
                </span>

                {displayedSourceType === "video" && (
                  <CheckCircle2 className="ml-auto size-4 text-primary" />
                )}
              </div>

              <p className="mt-2 text-xs text-muted-foreground">
                Process uploaded video files
              </p>
            </button>

            <button
              type="button"
              aria-pressed={displayedSourceType === "webcam"}
              disabled={settingsDisabled}
              onClick={() => handleSourceTypeChange("webcam")}
              className={`rounded-xl border p-4 text-left transition-colors disabled:cursor-not-allowed ${
                displayedSourceType === "webcam"
                  ? "border-primary/40 bg-primary/5"
                  : "hover:bg-muted/50"
              }`}
            >
              <div className="flex items-center gap-2">
                <Webcam className="size-5" />

                <span className="font-medium">
                  Webcam
                </span>

                {displayedSourceType === "webcam" && (
                  <CheckCircle2 className="ml-auto size-4 text-primary" />
                )}
              </div>

              <p className="mt-2 text-xs text-muted-foreground">
                Process live camera input
              </p>
            </button>
          </div>
        </div>

        {/* Recognition connection error */}

        {recognition.isError && (
          <div
            role="alert"
            className="flex items-center justify-between gap-3 rounded-lg border border-destructive/30 p-3 text-sm text-destructive"
          >
            <span>Recognition status unavailable.</span>

            <Button
              variant="outline"
              size="sm"
              onClick={() => void recognition.refetch()}
              disabled={recognition.isFetching}
            >
              Retry
            </Button>
          </div>
        )}

        {displayedSourceType === "video" ? (
          <>
            {/* Video selection */}

            <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
              <VideoSelector
                videos={items}
                value={currentFilename}
                onValueChange={handleSelect}
                disabled={isActive || isMutating}
                isLoading={videos.isPending}
              />

              <VideoUploadButton
                onUpload={handleUpload}
                isUploading={uploadVideo.isPending}
                disabled={isActive || deleteVideo.isPending || isControlMutating}
              />

              <Button
                type="button"
                variant="outline"
                size="icon"
                className="h-10 w-full sm:w-10"
                disabled={videos.isFetching || isMutating}
                onClick={() => void videos.refetch()}
                aria-label="Refresh videos"
              >
                <RefreshCw className="size-4" />
              </Button>
            </div>

            {/* Video list error */}

            {videos.isError && (
              <div
                role="alert"
                className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-destructive/30 p-4 text-sm text-destructive"
              >
                <div className="flex items-center gap-2">
                  <AlertCircle className="size-4 shrink-0" />

                  <span>{videos.error.message}</span>
                </div>

                <Button
                  variant="outline"
                  size="sm"
                  disabled={videos.isFetching}
                  onClick={() => void videos.refetch()}
                >
                  Retry
                </Button>
              </div>
            )}

            {/* Selected video details */}

            {videos.isPending ? (
              <div className="flex min-h-32 items-center justify-center gap-2 rounded-xl border text-sm text-muted-foreground">
                <LoaderCircle className="size-4 animate-spin" />
                Loading video sources...
              </div>
            ) : selectedVideo ? (
              <VideoDetails
                video={selectedVideo}
                onDelete={handleDelete}
                isDeleting={deleteVideo.isPending}
                deleteDisabled={
                  isActive || isMutating || statusUnavailable || videos.isError
                }
                isActiveSource={isActiveSource}
              />
            ) : isActive ? (
              <div className="rounded-xl border p-4 text-sm text-muted-foreground">
                Active source: {session?.source}
                <p className="mt-1 text-xs">
                  Video details are unavailable. Recognition can still be stopped.
                </p>
              </div>
            ) : !videos.isError ? (
              <div className="flex min-h-32 flex-col items-center justify-center gap-2 rounded-xl border border-dashed p-6 text-center">
                <FileVideo className="size-8 text-muted-foreground" />

                <p className="font-medium">No videos available</p>

                <p className="text-xs text-muted-foreground">
                  Upload a video to get started.
                </p>
              </div>
            ) : null}

            <p className="text-xs text-muted-foreground">
              Supported formats: MP4, AVI, MOV and MKV.
            </p>
          </>
        ) : (
          <div className="space-y-4">
            <div className="space-y-2">
              <label
                htmlFor="camera-device"
                className="text-sm font-medium"
              >
                Camera device
              </label>

              <select
                id="camera-device"
                value={displayedCameraIndex}
                disabled={settingsDisabled}
                onChange={(event) =>
                  handleCameraChange(event.target.value)
                }
                className="h-10 w-full rounded-md border bg-background px-3 text-sm disabled:opacity-50"
              >
                {CAMERA_INDEXES.map((index) => (
                  <option
                    key={index}
                    value={index}
                  >
                    {index === "0"
                      ? "Camera 0 — Default camera"
                      : `Camera ${index}`}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-start gap-3 rounded-xl border bg-muted/30 p-4">
              <div className="flex size-12 shrink-0 items-center justify-center rounded-lg border bg-background">
                <Webcam className="size-6" />
              </div>

              <div className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <p className="font-medium">
                    Live Camera {displayedCameraIndex}
                  </p>

                  <Badge variant="outline">
                    {isActive
                      ? (session?.status ?? "Active")
                      : "Selected"}
                  </Badge>
                </div>

                <p className="text-xs text-muted-foreground">
                  Uses a camera connected to the backend
                  machine. The live preview will appear
                  when recognition starts.
                </p>

                {!isActive && (
                  <p className="text-xs text-muted-foreground">
                    Ensure the camera is available and
                    camera permissions are enabled.
                  </p>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Recognition settings and controls */}

        <RecognitionControls
          direction={displayedDirection}
          frameInterval={displayedFrameInterval}
          publish={displayedPublish}
          onDirectionChange={setDirection}
          onFrameIntervalChange={setFrameInterval}
          onPublishChange={setPublish}
          onStart={() => void handleStart()}
          onStop={() => void handleStop()}
          settingsDisabled={settingsDisabled}
          canStart={canStart}
          canStop={canStop}
          isStarting={isStarting}
          isStopping={isStopping}
        />

        {/* Operation feedback */}

        {feedback && (
          <div
            role={feedback.type === "error" ? "alert" : "status"}
            className={
              feedback.type === "error"
                ? "flex items-center gap-2 rounded-lg border border-destructive/30 bg-destructive/5 p-3 text-sm text-destructive"
                : "flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-700 dark:border-emerald-900 dark:bg-emerald-950/30 dark:text-emerald-400"
            }
          >
            {feedback.type === "error" ? (
              <AlertCircle className="size-4 shrink-0" />
            ) : (
              <CheckCircle2 className="size-4 shrink-0" />
            )}

            <span className="min-w-0 break-words">{feedback.message}</span>
          </div>
        )}

        {/* Background recognition failure */}

        {session?.status === "failed" && (
          <div
            role="alert"
            className="flex items-start gap-3 rounded-xl border border-destructive/30 bg-destructive/5 p-4 text-destructive"
          >
            <AlertCircle className="mt-0.5 size-5 shrink-0" />

            <div className="min-w-0 space-y-1">
              <p className="text-sm font-semibold">Recognition failed</p>

              <p className="break-words text-xs">
                {session.error ?? "An unexpected recognition error occurred."}
              </p>
            </div>
          </div>
        )}

        {/* Live video preview */}

        <RecognitionVisualization
          session={session}
          statusUnavailable={statusUnavailable}
        />

        {/* Live recognition metrics */}

        <RecognitionMetrics session={session} />
      </CardContent>
    </Card>
  );
}
