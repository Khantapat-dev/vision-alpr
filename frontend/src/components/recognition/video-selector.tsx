
"use client";

import { FileVideo } from "lucide-react";

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

import type { Video } from "@/types/video";

interface VideoSelectorProps {
  videos: Video[];
  value: string;
  onValueChange: (filename: string) => void;
  disabled?: boolean;
  isLoading?: boolean;
}

export function VideoSelector({
  videos,
  value,
  onValueChange,
  disabled = false,
  isLoading = false,
}: VideoSelectorProps) {
  const selectedVideo = videos.find(
    (video) => video.filename === value,
  );

  return (
    <div className="min-w-0 flex-1 space-y-2">
      <label
        htmlFor="video-source"
        className="text-sm font-medium"
      >
        Video source
      </label>

      <Select
        value={value || null}
        onValueChange={(nextValue) => {
          if (typeof nextValue === "string") {
            onValueChange(nextValue);
          }
        }}
        disabled={
          disabled ||
          isLoading ||
          videos.length === 0
        }
      >
        <SelectTrigger
          id="video-source"
          className="h-10 w-full"
        >
          <FileVideo className="size-4 shrink-0 text-muted-foreground" />

          <SelectValue>
            {isLoading
              ? "Loading videos..."
              : selectedVideo?.display_name ??
                (videos.length === 0
                  ? "No videos available"
                  : "Select a video")}
          </SelectValue>
        </SelectTrigger>

        <SelectContent alignItemWithTrigger={false}>
          {videos.map((video) => (
            <SelectItem
              key={video.filename}
              value={video.filename}
            >
              <span className="truncate">
                {video.display_name}
              </span>

              <span className="text-xs text-muted-foreground">
                {video.is_uploaded
                  ? "Uploaded"
                  : "Sample"}
              </span>
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}
