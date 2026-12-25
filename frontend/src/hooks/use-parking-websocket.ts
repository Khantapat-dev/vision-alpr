
"use client";

import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { parkingKeys } from "@/hooks/use-parking";

import type {
  WebSocketEvent,
  WebSocketStatus,
} from "@/types/websocket";

const WS_URL =
  process.env.NEXT_PUBLIC_WS_URL ??
  "ws://127.0.0.1:8000/api/v1/ws";

export function useParkingWebSocket() {
  const queryClient = useQueryClient();

  const [status, setStatus] =
    useState<WebSocketStatus>("connecting");

  const [lastEventAt, setLastEventAt] =
    useState<string | null>(null);

  useEffect(() => {
    let socket: WebSocket | null = null;
    let disposed = false;
    let reconnectAttempts = 0;

    let reconnectTimer:
      | ReturnType<typeof setTimeout>
      | undefined;

    let heartbeatTimer:
      | ReturnType<typeof setInterval>
      | undefined;

    let lastPongAt = 0;

    function stopHeartbeat() {
      clearInterval(heartbeatTimer);
      heartbeatTimer = undefined;
    }

    function refreshParking() {
      void queryClient.invalidateQueries({
        queryKey: parkingKeys.all,
      });
    }

    function connect() {
      if (disposed) return;

      setStatus("connecting");

      const connection = new WebSocket(WS_URL);

      socket = connection;

      connection.onopen = () => {
        if (disposed) return;

        setStatus("connected");

        reconnectAttempts = 0;
        lastPongAt = Date.now();

        refreshParking();

        stopHeartbeat();

        heartbeatTimer = setInterval(() => {
          if (
            connection.readyState !== WebSocket.OPEN
          ) {
            return;
          }

          if (Date.now() - lastPongAt > 60_000) {
            connection.close();
            return;
          }

          connection.send("ping");
        }, 20_000);
      };

      connection.onmessage = (message) => {
        if (disposed) return;

        try {
          const event = JSON.parse(
            message.data,
          ) as WebSocketEvent;

          switch (event.type) {
            case "connection.established":
              break;

            case "parking.session_changed":
              setLastEventAt(event.timestamp);

              refreshParking();
              break;

            case "pong":
              lastPongAt = Date.now();
              break;
          }
        } catch (error) {
          console.error(
            "Invalid WebSocket message",
            error,
          );
        }
      };

      connection.onerror = () => {
        if (!disposed) {
          connection.close();
        }
      };

      connection.onclose = () => {
        stopHeartbeat();

        if (disposed) return;

        setStatus("disconnected");

        const delay = Math.min(
          1000 * 2 ** reconnectAttempts,
          30_000,
        );

        reconnectAttempts += 1;

        reconnectTimer = setTimeout(
          connect,
          delay,
        );
      };
    }

    connect();

    return () => {
      disposed = true;

      clearTimeout(reconnectTimer);
      stopHeartbeat();

      if (socket) {
        socket.onopen = null;
        socket.onmessage = null;
        socket.onerror = null;
        socket.onclose = null;

        socket.close();
      }
    };
  }, [queryClient]);

  return {
    status,
    lastEventAt,
    isConnected: status === "connected",
  };
}
