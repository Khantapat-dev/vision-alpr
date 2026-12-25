
import asyncio
import logging

from fastapi import WebSocket


logger = logging.getLogger(__name__)


class ConnectionManager:

    def __init__(self):

        self.connections: set[WebSocket] = set()

        self.broadcast_lock = asyncio.Lock()


    @property
    def total_connections(self) -> int:

        return len(self.connections)


    async def connect(
        self,
        websocket: WebSocket
    ) -> None:

        await websocket.accept()

        self.connections.add(websocket)


    def disconnect(
        self,
        websocket: WebSocket
    ) -> None:

        self.connections.discard(websocket)


    async def broadcast(
        self,
        message: dict
    ) -> None:

        async with self.broadcast_lock:

            connections = list(self.connections)

            for connection in connections:

                try:

                    await asyncio.wait_for(
                        connection.send_json(message),
                        timeout=2.0
                    )

                except Exception:

                    logger.warning(
                        "WebSocket broadcast failed"
                    )

                    self.disconnect(connection)

                    try:
                        await connection.close()
                    except Exception:
                        pass


manager = ConnectionManager()
