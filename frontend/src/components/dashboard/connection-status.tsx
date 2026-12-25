
import { cn } from "@/lib/utils";

import type {
  WebSocketStatus,
} from "@/types/websocket";

interface ConnectionStatusProps {
  status: WebSocketStatus;
}

export function ConnectionStatus({
  status,
}: ConnectionStatusProps) {
  const config = {
    connected: {
      label: "Live",
      dot: "bg-emerald-500",
      text: "text-emerald-600",
    },
    connecting: {
      label: "Connecting",
      dot: "bg-amber-500",
      text: "text-amber-600",
    },
    disconnected: {
      label: "Disconnected",
      dot: "bg-red-500",
      text: "text-red-600",
    },
  }[status];

  return (
    <div
      role="status"
      className={cn(
        "flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium",
        config.text,
      )}
    >
      <span className="relative flex size-2">
        {status === "connected" && (
          <span className="absolute inline-flex size-full animate-ping rounded-full bg-emerald-400 opacity-75" />
        )}

        <span
          className={cn(
            "relative inline-flex size-2 rounded-full",
            config.dot,
          )}
        />
      </span>

      {config.label}
    </div>
  );
}
