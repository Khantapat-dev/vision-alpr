"use client";

import { useQuery } from "@tanstack/react-query";
import { cameraService } from "@/services/camera.service";

export function useCameras() {
  return useQuery({
    queryKey: ["cameras"],
    queryFn: ({ signal }) =>
      cameraService.getCameras(signal),
    staleTime: 60_000,
  });
}