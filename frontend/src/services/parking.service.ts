
import { apiFetch } from "@/services/api";

import type {
  ParkingSessionParams,
  ParkingSessionResponse,
  ParkingSummary,
} from "@/types/parking";

export const parkingService = {
  getSessions(
    params: ParkingSessionParams = {},
    signal?: AbortSignal,
  ) {
    const query = new URLSearchParams();

    if (params.page !== undefined) {
      query.set("page", String(params.page));
    }

    if (params.page_size !== undefined) {
      query.set("page_size", String(params.page_size));
    }

    if (params.search?.trim()) {
      query.set("search", params.search.trim());
    }

    if (params.status) {
      query.set("status", params.status);
    }

    const queryString = query.toString();

    return apiFetch<ParkingSessionResponse>(
      `/parking/sessions${queryString ? `?${queryString}` : ""}`,
      { signal },
    );
  },

  getSummary(signal?: AbortSignal) {
    return apiFetch<ParkingSummary>(
      "/parking/summary",
      { signal },
    );
  },
};
