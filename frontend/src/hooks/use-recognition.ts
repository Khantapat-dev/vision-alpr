
"use client";

import {
  useQuery,
  useMutation,
  useQueryClient,
} from "@tanstack/react-query";

import { recognitionService } from "@/services/recognition.service";

import {
  isRecognitionActive,
  type RecognitionStartRequest,
} from "@/types/recognition";

export const recognitionKeys = {
  all: ["recognition"] as const,

  status: () =>
    [...recognitionKeys.all, "status"] as const,
};

export function useRecognitionStatus() {
  return useQuery({
    queryKey: recognitionKeys.status(),

    queryFn: ({ signal }) =>
      recognitionService.getStatus(signal),

    staleTime: 0,

    refetchInterval: (query) => {
      const status = query.state.data?.status;

      return isRecognitionActive(status)
        ? 500
        : 5000;
    },

    refetchIntervalInBackground: false,

    refetchOnWindowFocus: true,
  });
}

export function useStartRecognition() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (
      payload: RecognitionStartRequest,
    ) =>
      recognitionService.startRecognition(
        payload,
      ),

    retry: false,

    onMutate: async () => {
      await queryClient.cancelQueries({
        queryKey: recognitionKeys.status(),
      });
    },

    onSuccess: (response) => {
      queryClient.setQueryData(
        recognitionKeys.status(),
        response.session,
      );
    },

    onSettled: async () => {
      await queryClient.invalidateQueries({
        queryKey: recognitionKeys.status(),
      });
    },
  });
}

export function useStopRecognition() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: () =>
      recognitionService.stopRecognition(),

    retry: false,

    onMutate: async () => {
      await queryClient.cancelQueries({
        queryKey: recognitionKeys.status(),
      });
    },

    onSuccess: (response) => {
      queryClient.setQueryData(
        recognitionKeys.status(),
        response.session,
      );
    },

    onSettled: async () => {
      await queryClient.invalidateQueries({
        queryKey: recognitionKeys.status(),
      });
    },
  });
}
