
import { ScanLine, RefreshCw } from "lucide-react";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

interface DashboardHeaderProps {
  isFetching: boolean;
  onRefresh: () => void;
}

export function DashboardHeader({
  isFetching,
  onRefresh,
}: DashboardHeaderProps) {
  return (
    <header className="sticky top-0 z-40 border-b bg-background/95 backdrop-blur">
      <div className="mx-auto flex h-16 max-w-[1600px] items-center justify-between px-4 md:px-8">
        <div className="flex items-center gap-3">
          <div className="flex size-10 items-center justify-center rounded-lg bg-primary text-primary-foreground">
            <ScanLine className="size-6" />
          </div>

          <div>
            <h1 className="text-lg font-bold tracking-widest">
              VISION
            </h1>

            <p className="hidden text-xs text-muted-foreground sm:block">
              Intelligent Parking Management
            </p>
          </div>
        </div>

        <Button
          variant="outline"
          size="sm"
          onClick={onRefresh}
          disabled={isFetching}
          aria-label="Refresh dashboard"
        >
          <RefreshCw
            className={cn(
              "size-4",
              isFetching && "animate-spin",
            )}
          />

          <span className="hidden sm:inline">
            Refresh
          </span>
        </Button>
      </div>
    </header>
  );
}
