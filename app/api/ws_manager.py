from fastapi import WebSocket


class ConnectionManager:
    def __init__(self) -> None:
        self.user_sockets: dict[str, WebSocket] = {}
        self.agent_sockets: set[WebSocket] = set()

    async def connect_user(self, session_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self.user_sockets[session_id] = ws

    def disconnect_user(self, session_id: str) -> None:
        self.user_sockets.pop(session_id, None)

    async def send_to_user(self, session_id: str, payload: dict) -> None:
        ws = self.user_sockets.get(session_id)
        if ws:
            try:
                await ws.send_json(payload)
            except Exception:
                self.disconnect_user(session_id)

    async def connect_agent(self, ws: WebSocket) -> None:
        await ws.accept()
        self.agent_sockets.add(ws)

    def disconnect_agent(self, ws: WebSocket) -> None:
        self.agent_sockets.discard(ws)

    async def broadcast_to_agents(self, payload: dict) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.agent_sockets):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect_agent(ws)


ws_manager = ConnectionManager()
