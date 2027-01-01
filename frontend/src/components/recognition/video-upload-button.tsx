
"use client";

import {
  useRef,
  type ChangeEvent,
} from "react";

import {
  LoaderCircle,
  Upload,
} from "lucide-react";

import { Button } from "@/components/ui/button";

interface VideoUploadButtonProps {
  onUpload: (file: File) => void;
  isUploading?: boolean;
  disabled?: boolean;
}

export function VideoUploadButton({
  onUpload,
  isUploading = false,
  disabled = false,
}: VideoUploadButtonProps) {
  const inputRef =
    useRef<HTMLInputElement>(null);

  function handleFileChange(
    event: ChangeEvent<HTMLInputElement>,
  ) {
    const file = event.target.files?.[0];

    event.target.value = "";

    if (!file || disabled || isUploading) {
      return;
    }

    onUpload(file);
  }

  return (
    <>
      <input
        ref={inputRef}
        type="file"
        accept=".mp4,.avi,.mov,.mkv"
        className="hidden"
        onChange={handleFileChange}
        disabled={disabled || isUploading}
      />

      <Button
        type="button"
        variant="outline"
        className="h-10"
        disabled={disabled || isUploading}
        onClick={() =>
          inputRef.current?.click()
        }
      >
        {isUploading ? (
          <LoaderCircle className="size-4 animate-spin" />
        ) : (
          <Upload className="size-4" />
        )}

        {isUploading
          ? "Uploading..."
          : "Upload Video"}
      </Button>
    </>
  );
}
