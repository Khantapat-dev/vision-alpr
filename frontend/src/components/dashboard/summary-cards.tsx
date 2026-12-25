
import {
  CarFront,
  ParkingCircle,
  ClockAlert,
  Wallet,
  type LucideIcon,
} from "lucide-react";

import {
  Card,
  CardContent,
} from "@/components/ui/card";

import { Skeleton } from "@/components/ui/skeleton";

import {
  formatCurrency,
  formatNumber,
} from "@/lib/formatters";

import type { ParkingSummary } from "@/types/parking";

interface SummaryCardProps {
  title: string;
  value: string;
  description: string;
  icon: LucideIcon;
  isLoading: boolean;
}

function SummaryCard({
  title,
  value,
  description,
  icon: Icon,
  isLoading,
}: SummaryCardProps) {
  return (
    <Card className="py-0 shadow-none">
      <CardContent className="space-y-4 p-5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-sm font-medium text-muted-foreground">
            {title}
          </span>

          <Icon className="size-5 shrink-0 text-muted-foreground" />
        </div>

        {isLoading ? (
          <Skeleton className="h-9 w-24" />
        ) : (
          <p className="text-2xl font-semibold tracking-tight tabular-nums md:text-3xl">
            {value}
          </p>
        )}

        <p className="text-xs text-muted-foreground">
          {description}
        </p>
      </CardContent>
    </Card>
  );
}

interface SummaryCardsProps {
  data?: ParkingSummary;
  isLoading: boolean;
}

export function SummaryCards({
  data,
  isLoading,
}: SummaryCardsProps) {
  const cards = [
    {
      title: "Total Sessions",
      value: formatNumber(data?.total_sessions ?? 0),
      description: "All recorded parking sessions",
      icon: CarFront,
    },
    {
      title: "Currently Parked",
      value: formatNumber(data?.active_sessions ?? 0),
      description: "Vehicles inside the parking area",
      icon: ParkingCircle,
    },
    {
      title: "Overtime Vehicles",
      value: formatNumber(data?.overtime_sessions ?? 0),
      description: "Vehicles exceeding the free period",
      icon: ClockAlert,
    },
    {
      title: "Total Parking Fees",
      value: formatCurrency(data?.total_parking_fee ?? 0),
      description: "Fees from completed sessions",
      icon: Wallet,
    },
  ];

  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4 lg:gap-4">
      {cards.map((card) => (
        <SummaryCard
          key={card.title}
          {...card}
          isLoading={isLoading}
        />
      ))}
    </div>
  );
}
