
export interface Video {
  filename: string;
  display_name: string;
  extension: string;
  size_bytes: number;
  modified_at: string;
  is_uploaded: boolean;
}

export interface VideoListResponse {
  items: Video[];
  total: number;
}

export interface VideoUploadResponse {
  message: string;
  video: Video;
}

export interface VideoDeleteResponse {
  message: string;
  filename: string;
}
