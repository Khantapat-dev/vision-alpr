
"use client";

import {
  keepPreviousData,
  useQuery,
} from "@tanstack/react-query";

import { parkingService } from "@/services/parking.service";

import type {
  ParkingSessionParams,
} from "@/types/parking";

export const parkingKeys = {
  all: ["parking"] as const,

  sessions: () =>
    [...parkingKeys.all, "sessions"] as const,

  sessionList: (params: ParkingSessionParams) =>
    [...parkingKeys.sessions(), params] as const,

  summary: () =>
    [...parkingKeys.all, "summary"] as const,
};

export function useParkingSessions(
  params: ParkingSessionParams = {},
) {
  return useQuery({
    queryKey: parkingKeys.sessionList(params),

    queryFn: ({ signal }) =>
      parkingService.getSessions(params, signal),

    placeholderData: keepPreviousData,

    refetchInterval: 30_000,
  });
}

export function useParkingSummary() {
  return useQuery({
    queryKey: parkingKeys.summary(),

    queryFn: ({ signal }) =>
      parkingService.getSummary(signal),

    refetchInterval: 30_000,
  });
}
