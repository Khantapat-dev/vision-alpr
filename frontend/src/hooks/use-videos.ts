
"use client";

import {
  useQuery,
  useMutation,
  useQueryClient,
} from "@tanstack/react-query";

import { videoService } from "@/services/video.service";

export const videoKeys = {
  all: ["videos"] as const,

  list: () =>
    [...videoKeys.all, "list"] as const,

  detail: (filename: string) =>
    [...videoKeys.all, "detail", filename] as const,
};

export function useVideos() {
  return useQuery({
    queryKey: videoKeys.list(),

    queryFn: ({ signal }) =>
      videoService.getVideos(signal),

    staleTime: 30_000,
  });
}

export function useVideo(filename: string) {
  return useQuery({
    queryKey: videoKeys.detail(filename),

    queryFn: ({ signal }) =>
      videoService.getVideo(filename, signal),

    enabled: Boolean(filename),

    staleTime: 30_000,
  });
}

export function useUploadVideo() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (file: File) =>
      videoService.uploadVideo(file),

    retry: false,

    onSuccess: async (response) => {
      queryClient.setQueryData(
        videoKeys.detail(response.video.filename),
        response.video,
      );

      await queryClient.invalidateQueries({
        queryKey: videoKeys.list(),
      });
    },
  });
}

export function useDeleteVideo() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (filename: string) =>
      videoService.deleteVideo(filename),

    retry: false,

    onSuccess: async (response) => {
      queryClient.removeQueries({
        queryKey: videoKeys.detail(
          response.filename,
        ),
        exact: true,
      });

      await queryClient.invalidateQueries({
        queryKey: videoKeys.list(),
      });
    },
  });
}
