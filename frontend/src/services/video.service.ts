
import { apiFetch } from "@/services/api";

import type {
  Video,
  VideoListResponse,
  VideoUploadResponse,
  VideoDeleteResponse,
} from "@/types/video";

export const videoService = {
  getVideos(signal?: AbortSignal) {
    return apiFetch<VideoListResponse>(
      "/videos",
      { signal },
    );
  },

  getVideo(
    filename: string,
    signal?: AbortSignal,
  ) {
    return apiFetch<Video>(
      `/videos/${encodeURIComponent(filename)}`,
      { signal },
    );
  },

  uploadVideo(file: File) {
    const formData = new FormData();

    formData.append("file", file);

    return apiFetch<VideoUploadResponse>(
      "/videos/upload",
      {
        method: "POST",
        body: formData,
      },
    );
  },

  deleteVideo(filename: string) {
    return apiFetch<VideoDeleteResponse>(
      `/videos/${encodeURIComponent(filename)}`,
      {
        method: "DELETE",
      },
    );
  },
};
