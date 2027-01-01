
"use client";

import {
  FileVideo,
  LoaderCircle,
  Trash2,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

import {
  formatDate,
  formatTime,
} from "@/lib/formatters";

import type { Video } from "@/types/video";

interface VideoDetailsProps {
  video: Video;
  onDelete: () => void;
  isDeleting?: boolean;
  deleteDisabled?: boolean;
  isActiveSource?: boolean;
}

function formatFileSize(bytes: number) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(2)} KB`;
  }

  return `${(
    bytes / (1024 * 1024)
  ).toFixed(2)} MB`;
}

export function VideoDetails({
  video,
  onDelete,
  isDeleting = false,
  deleteDisabled = false,
  isActiveSource = false,
}: VideoDetailsProps) {
  return (
    <div className="space-y-4 rounded-xl border bg-muted/30 p-4">
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex size-12 shrink-0 items-center justify-center rounded-lg border bg-background">
          <FileVideo className="size-6 text-muted-foreground" />
        </div>

        <div className="min-w-0 flex-1">
          <p
            className="truncate font-medium"
            title={video.display_name}
          >
            {video.display_name}
          </p>

          <p className="mt-1 text-xs text-muted-foreground">
            {video.extension
              .replace(".", "")
              .toUpperCase()}

            {" · "}

            {formatFileSize(video.size_bytes)}
          </p>
        </div>

        <Badge variant="outline">
          {video.is_uploaded
            ? "Uploaded"
            : "Sample"}
        </Badge>

        {isActiveSource && (
          <Badge variant="outline">
            In use
          </Badge>
        )}

        {video.is_uploaded && (
          <Button
            type="button"
            variant="destructive"
            size="icon"
            disabled={
              deleteDisabled ||
              isDeleting ||
              isActiveSource
            }
            onClick={onDelete}
            aria-label={`Delete ${video.display_name}`}
            title="Delete video"
          >
            {isDeleting ? (
              <LoaderCircle className="size-4 animate-spin" />
            ) : (
              <Trash2 className="size-4" />
            )}
          </Button>
        )}
      </div>

      <div className="grid grid-cols-2 gap-3 border-t pt-3 sm:grid-cols-3">
        <div>
          <p className="text-xs text-muted-foreground">
            File size
          </p>

          <p className="mt-1 text-sm font-medium">
            {formatFileSize(video.size_bytes)}
          </p>
        </div>

        <div>
          <p className="text-xs text-muted-foreground">
            Modified date
          </p>

          <p className="mt-1 text-sm font-medium">
            {formatDate(video.modified_at)}
          </p>
        </div>

        <div>
          <p className="text-xs text-muted-foreground">
            Modified time
          </p>

          <p className="mt-1 text-sm font-medium">
            {formatTime(video.modified_at)}
          </p>
        </div>
      </div>

      {!video.is_uploaded && (
        <p className="text-xs text-muted-foreground">
          Sample videos cannot be deleted.
        </p>
      )}

      {isActiveSource && (
        <p className="text-xs text-muted-foreground">
          This video is currently being used by
          recognition.
        </p>
      )}
    </div>
  );
}
