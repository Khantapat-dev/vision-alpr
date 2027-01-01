
"use client";

import {
  useQuery,
  useMutation,
  useQueryClient,
} from "@tanstack/react-query";

import { overlayService } from "@/services/overlay.service";

import type { OverlayOptions } from "@/types/overlay";

export const overlayKeys = {
  all: ["overlay"] as const,

  options: () =>
    [...overlayKeys.all, "options"] as const,
};

export function useOverlayOptions() {
  return useQuery({
    queryKey: overlayKeys.options(),

    queryFn: ({ signal }) =>
      overlayService.getOptions(signal),

    staleTime: 0,

    refetchOnWindowFocus: true,
  });
}

export function useUpdateOverlay() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (options: OverlayOptions) =>
      overlayService.updateOptions(options),

    retry: false,

    onMutate: async () => {
      await queryClient.cancelQueries({
        queryKey: overlayKeys.options(),
      });
    },

    onSuccess: (options) => {
      queryClient.setQueryData(
        overlayKeys.options(),
        options,
      );
    },

    onSettled: async () => {
      await queryClient.invalidateQueries({
        queryKey: overlayKeys.options(),
      });
    },
  });
}

export function useResetOverlay() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: () =>
      overlayService.resetOptions(),

    retry: false,

    onMutate: async () => {
      await queryClient.cancelQueries({
        queryKey: overlayKeys.options(),
      });
    },

    onSuccess: (options) => {
      queryClient.setQueryData(
        overlayKeys.options(),
        options,
      );
    },

    onSettled: async () => {
      await queryClient.invalidateQueries({
        queryKey: overlayKeys.options(),
      });
    },
  });
}
