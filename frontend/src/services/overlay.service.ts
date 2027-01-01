
import { apiFetch } from "@/services/api";

import type { OverlayOptions } from "@/types/overlay";

export const overlayService = {
  getOptions(signal?: AbortSignal) {
    return apiFetch<OverlayOptions>(
      "/recognition/overlay",
      {
        signal,
        cache: "no-store",
      },
    );
  },

  updateOptions(options: OverlayOptions) {
    return apiFetch<OverlayOptions>(
      "/recognition/overlay",
      {
        method: "PUT",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(options),
      },
    );
  },

  resetOptions() {
    return apiFetch<OverlayOptions>(
      "/recognition/overlay/reset",
      {
        method: "POST",
      },
    );
  },
};
