
import { CarFront } from "lucide-react";

import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";

import {
  formatDate,
  formatTime,
  formatCurrency,
  formatDuration,
} from "@/lib/formatters";

import type { ParkingSession } from "@/types/parking";

interface ParkingTableProps {
  items: ParkingSession[];
  isLoading: boolean;
}

function ParkingRemark({
  parking,
}: {
  parking: ParkingSession;
}) {
  const hasFee = Number(parking.estimated_fee) > 0;

  if (parking.status === "active") {
    return (
      <div className="flex flex-col items-start gap-1">
        {hasFee ? (
          <Badge className="border-amber-200 bg-amber-50 text-amber-700">
            Overtime
          </Badge>
        ) : (
          <Badge className="border-emerald-200 bg-emerald-50 text-emerald-700">
            Active
          </Badge>
        )}

        {hasFee && (
          <span className="text-sm font-medium text-amber-600">
            {formatCurrency(parking.estimated_fee)}
          </span>
        )}
      </div>
    );
  }

  return (
    <div className="flex flex-col items-start gap-1">
      <Badge variant="secondary">Completed</Badge>

      <span className="text-sm font-medium">
        {hasFee
          ? formatCurrency(parking.parking_fee)
          : "Free parking"}
      </span>
    </div>
  );
}

export function ParkingTable({
  items,
  isLoading,
}: ParkingTableProps) {
  return (
    <div className="overflow-x-auto rounded-lg border">
      <Table className="min-w-[850px]">
        <TableHeader className="bg-muted/50">
          <TableRow>
            <TableHead className="pl-4">Date</TableHead>
            <TableHead>Entry time</TableHead>
            <TableHead>License plate</TableHead>
            <TableHead>Location</TableHead>
            <TableHead>Exit time</TableHead>
            <TableHead>Remark</TableHead>
          </TableRow>
        </TableHeader>

        <TableBody>
          {isLoading ? (
            Array.from({ length: 5 }).map((_, index) => (
              <TableRow key={index}>
                {Array.from({ length: 6 }).map((_, cell) => (
                  <TableCell key={cell} className="h-20">
                    <Skeleton className="h-5 w-24" />
                  </TableCell>
                ))}
              </TableRow>
            ))
          ) : items.length === 0 ? (
            <TableRow>
              <TableCell colSpan={6} className="h-64">
                <div className="flex flex-col items-center justify-center gap-3">
                  <div className="rounded-full bg-muted p-4">
                    <CarFront className="size-7 text-muted-foreground" />
                  </div>

                  <p className="font-medium">
                    No parking records
                  </p>

                  <p className="text-sm text-muted-foreground">
                    No records match your current filters.
                  </p>
                </div>
              </TableCell>
            </TableRow>
          ) : (
            items.map((parking) => (
              <TableRow key={parking.id}>
                <TableCell className="py-4 pl-4">
                  {formatDate(parking.entry_at)}
                </TableCell>

                <TableCell className="tabular-nums">
                  <div>{formatTime(parking.entry_at)}</div>

                  <div className="text-xs text-muted-foreground">
                    {formatDuration(parking.duration_minutes)}
                  </div>
                </TableCell>

                <TableCell>
                  <div className="font-semibold tracking-wide">
                    {parking.plate}
                  </div>

                  <div className="text-xs text-muted-foreground">
                    {parking.province}
                  </div>
                </TableCell>

                <TableCell>{parking.location}</TableCell>

                <TableCell className="tabular-nums">
                  {formatTime(parking.exit_at)}

                  {parking.exit_at &&
                    formatDate(parking.exit_at) !==
                      formatDate(parking.entry_at) && (
                      <div className="text-xs text-muted-foreground">
                        {formatDate(parking.exit_at)}
                      </div>
                    )}
                </TableCell>

                <TableCell>
                  <ParkingRemark parking={parking} />
                </TableCell>
              </TableRow>
            ))
          )}
        </TableBody>
      </Table>
    </div>
  );
}
