# main.py
from fastapi import FastAPI
import socketio
import uvicorn

from main import answer_query

# Create Async Socket.IO server (ASGI mode)
sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")
app = FastAPI()

# Wrap Socket.IO server and FastAPI app into an ASGI app
socket_app = socketio.ASGIApp(sio, app)


@sio.event
async def connect(sid, environ):
    print("Connected:", sid)


@sio.event
async def send_message(sid, data):
    print("Received message:", data)
    print(data)
    response = answer_query("OYvlznJ4IZQ", data["message"])
    await sio.emit("reply", {"username": "bot", "message": response}, to=sid)


@sio.event
async def disconnect(sid):
    print("Disconnected:", sid)


if __name__ == "__main__":
    uvicorn.run(socket_app, host="127.0.0.1", port=8000)
