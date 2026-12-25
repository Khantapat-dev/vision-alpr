import { apiFetch } from "@/services/api";
import type { Camera } from "@/types/camera";

export const cameraService = {
  getCameras(signal?: AbortSignal) {
    return apiFetch<Camera[]>("/cameras", { signal });
  },
};