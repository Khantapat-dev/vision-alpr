
import { Search, X } from "lucide-react";

import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";

import type { ParkingStatus } from "@/types/parking";

export type StatusFilter = "all" | ParkingStatus;

interface ParkingFiltersProps {
  search: string;
  status: StatusFilter;
  onSearchChange: (value: string) => void;
  onStatusChange: (value: StatusFilter) => void;
}

export function ParkingFilters({
  search,
  status,
  onSearchChange,
  onStatusChange,
}: ParkingFiltersProps) {
  return (
    <div className="flex flex-col gap-3 sm:flex-row">
      <div className="relative w-full sm:max-w-sm">
        <Search className="absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />

        <Input
          value={search}
          onChange={(event) =>
            onSearchChange(event.target.value)
          }
          placeholder="Search license plate..."
          aria-label="Search license plate"
          maxLength={100}
          className="h-10 pr-10 pl-9"
        />

        {search && (
          <Button
            variant="ghost"
            size="icon"
            aria-label="Clear search"
            className="absolute top-1/2 right-1 size-8 -translate-y-1/2"
            onClick={() => onSearchChange("")}
          >
            <X className="size-4" />
          </Button>
        )}
      </div>

      <select
        value={status}
        aria-label="Parking status"
        onChange={(event) =>
          onStatusChange(event.target.value as StatusFilter)
        }
        className="h-10 rounded-md border bg-background px-3 text-sm outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <option value="all">All status</option>
        <option value="active">Active</option>
        <option value="completed">Completed</option>
      </select>
    </div>
  );
}
