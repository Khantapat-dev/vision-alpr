
from datetime import datetime, timezone

from fastapi import (
    APIRouter,
    WebSocket,
    WebSocketDisconnect
)

from app.realtime.manager import manager
from app.core.config import settings


router = APIRouter()


@router.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket
):

    origin = websocket.headers.get("origin")

    if (
        origin is not None
        and origin not in settings.cors_origins
    ):

        await websocket.close(code=1008)
        return

    await manager.connect(websocket)

    try:

        await websocket.send_json({
            "type": "connection.established",
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat()
        })

        while True:

            message = await websocket.receive_text()

            if message == "ping":

                await websocket.send_json({
                    "type": "pong"
                })

    except WebSocketDisconnect:

        pass

    finally:

        manager.disconnect(websocket)
