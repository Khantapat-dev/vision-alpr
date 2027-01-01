
"use client";

import { useState } from "react";

import {
  AlertCircle,
  Camera,
  RefreshCw,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";

import {
  RecognitionPanel,
} from "@/components/recognition/recognition-panel";

import { DashboardHeader } from "./dashboard-header";
import { SummaryCards } from "./summary-cards";
import { ParkingFilters } from "./parking-filters";
import { ParkingTable } from "./parking-table";
import { ParkingPagination } from "./parking-pagination";

import type { StatusFilter } from "./parking-filters";

import {
  useParkingSessions,
  useParkingSummary,
} from "@/hooks/use-parking";

import { useCameras } from "@/hooks/use-cameras";
import { useDebounce } from "@/hooks/use-debounce";

import {
  useParkingWebSocket,
} from "@/hooks/use-parking-websocket";

import { ConnectionStatus } from "./connection-status";
import { formatTime } from "@/lib/formatters";

const PAGE_SIZE = 10;

export function DashboardContent() {
  const [search, setSearch] = useState("");

  const [status, setStatus] =
    useState<StatusFilter>("all");

  const [page, setPage] = useState(1);

  const debouncedSearch =
    useDebounce(search, 400);

  const sessions = useParkingSessions({
    page,
    page_size: PAGE_SIZE,
    search: debouncedSearch,
    status:
      status === "all"
        ? undefined
        : status,
  });

  const summary = useParkingSummary();
  const cameras = useCameras();

  const realtime = useParkingWebSocket();

  const isFetching =
    sessions.isFetching ||
    summary.isFetching ||
    cameras.isFetching;

  const isSearching =
    search !== debouncedSearch;

  const error =
    sessions.error ??
    summary.error ??
    cameras.error;

  function handleSearchChange(value: string) {
    setSearch(value);
    setPage(1);
  }

  function handleStatusChange(
    value: StatusFilter,
  ) {
    setStatus(value);
    setPage(1);
  }

  function handleRefresh() {
    void Promise.all([
      sessions.refetch(),
      summary.refetch(),
      cameras.refetch(),
    ]);
  }

  const activeCameras =
    cameras.data?.filter(
      (camera) => camera.is_active,
    ).length ?? 0;

  return (
    <div className="min-h-screen bg-muted/20">
      <DashboardHeader
        isFetching={isFetching}
        onRefresh={handleRefresh}
      />

      <main className="mx-auto max-w-[1600px] space-y-6 px-4 py-6 md:px-8 md:py-8">
        <section className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
          <div>
            <h2 className="text-2xl font-semibold tracking-tight md:text-3xl">
              Parking Overview
            </h2>

            <p className="mt-1 text-sm text-muted-foreground">
              Monitor vehicle entries, exits and parking fees.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <ConnectionStatus
              status={realtime.status}
            />

            <Badge
              variant="outline"
              className="w-fit gap-2 px-3 py-1.5"
            >
              <Camera className="size-4" />

              {cameras.isPending
                ? "Loading cameras..."
                : cameras.isError
                  ? "Camera configuration unavailable"
                  : `${activeCameras} enabled cameras`}
            </Badge>
          </div>
        </section>

        {error && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-red-200 bg-red-50 p-4 text-red-700"
          >
            <div className="flex items-center gap-3">
              <AlertCircle className="size-5 shrink-0" />

              <div>
                <p className="text-sm font-semibold">
                  Unable to load dashboard data
                </p>

                <p className="text-xs">
                  {error.message}
                </p>
              </div>
            </div>

            <Button
              variant="outline"
              size="sm"
              onClick={handleRefresh}
              disabled={isFetching}
            >
              <RefreshCw className="size-4" />

              Retry
            </Button>
          </div>
        )}

        <RecognitionPanel />

        {summary.data || summary.isPending ? (
          <SummaryCards
            data={summary.data}
            isLoading={summary.isPending}
          />
        ) : (
          <div className="rounded-lg border bg-background p-6 text-sm text-muted-foreground">
            Parking summary unavailable.
          </div>
        )}

        <section className="space-y-5 rounded-xl border bg-card p-4 md:p-6">
          <div className="flex items-center justify-between gap-3">
            <div>
              <h3 className="text-lg font-semibold">
                Parking Records
              </h3>

              <p className="mt-1 text-sm text-muted-foreground">
                Vehicle entry and exit history
              </p>
            </div>

            {(sessions.isFetching ||
              isSearching) && (
              <span className="flex items-center gap-2 text-xs text-muted-foreground">
                <RefreshCw className="size-3 animate-spin" />

                Updating...
              </span>
            )}
          </div>

          <ParkingFilters
            search={search}
            status={status}
            onSearchChange={handleSearchChange}
            onStatusChange={handleStatusChange}
          />

          {sessions.isError && !sessions.data ? (
            <div className="rounded-lg border p-10 text-center text-sm text-muted-foreground">
              Parking records unavailable.
            </div>
          ) : (
            <>
              <ParkingTable
                items={sessions.data?.items ?? []}
                isLoading={sessions.isPending}
              />

              {sessions.data && (
                <ParkingPagination
                  page={sessions.data.page}
                  pageSize={PAGE_SIZE}
                  total={sessions.data.total}
                  isFetching={
                    sessions.isFetching ||
                    isSearching
                  }
                  onPageChange={setPage}
                />
              )}
            </>
          )}
        </section>

        <footer className="flex flex-col justify-between gap-2 text-xs text-muted-foreground sm:flex-row">
          <span>Vision ALPR System v1.0</span>

          <div className="flex flex-wrap gap-3">
            {realtime.lastEventAt && (
              <span>
                Last event:{" "}
                {formatTime(realtime.lastEventAt)}
              </span>
            )}

            <span>Asia/Bangkok (UTC+7)</span>

            <span>
              {realtime.isConnected
                ? "Real-time updates"
                : "Polling every 30s"}
            </span>
          </div>
        </footer>
      </main>
    </div>
  );
}
