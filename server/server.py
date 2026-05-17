"""server.py - Async WebSocket Chat Server
"""

import asyncio
import websockets
import json
import time
import logging
from asyncio import Lock

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

#Shared State
clients: dict = {}        # {websocket: username}
message_buffer: list = [] # history pesan (max 1000)
seq_counter: int = 0      # Lamport logical clock
state_lock = Lock()       # SYNCHRONIZATION: cegah race condition


async def handle_client(websocket):
    """
    ASYNC PROGRAMMING: setiap klien = satu coroutine.
    Event loop menjalankan ribuan coroutine secara non-blocking dalam SATU thread.
    Berbeda dengan thread-per-request yang boros resource.
    """
    username = None
    try:
        # Registrasi klien
        reg = json.loads(await websocket.recv())
        username = reg.get("username", f"User_{id(websocket) % 9999}")

        # SYNCHRONIZATION - critical section: update shared state
        async with state_lock:
            global seq_counter
            clients[websocket] = username
            seq_counter += 1
            join_msg = {
                "type": "system",
                "text": f">>> {username} bergabung",
                "seq": seq_counter,
                "ts": time.time(),
                "online": len(clients)
            }
            message_buffer.append(join_msg)

        log.info(f"(+) {username} | online={len(clients)}")
        await broadcast(join_msg)

        # Loop utama: terima pesan secara async (non-blocking)
        async for raw in websocket:
            await process_message(websocket, raw)

    except (websockets.exceptions.ConnectionClosedOK,
            websockets.exceptions.ConnectionClosedError):
        pass
    except json.JSONDecodeError:
        log.warning("Pesan tidak valid (bukan JSON)")
    finally:
        async with state_lock:
            clients.pop(websocket, None)
        if username:
            log.info(f"(-) {username} | online={len(clients)}")
            leave_msg = {
                "type": "system",
                "text": f"<<< {username} keluar",
                "seq": -1,
                "ts": time.time(),
                "online": len(clients)
            }
            await broadcast(leave_msg)


async def process_message(websocket, raw: str):
    """
    SYNCHRONIZATION: seq_counter di-increment dalam Lock sehingga
    tidak ada dua pesan yang mendapat nomor urut sama (race condition).
    """
    global seq_counter
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return

    text = data.get("text", "").strip()
    if not text:
        return

    async with state_lock:  # atomic sequence assignment
        seq_counter += 1
        sender = clients.get(websocket, "unknown")
        msg = {
            "type": "chat",
            "from": sender,
            "text": text,
            "seq": seq_counter,
            "ts": time.time()
        }
        message_buffer.append(msg)
        if len(message_buffer) > 1000:
            message_buffer.pop(0)

    log.info(f"[seq={msg['seq']}] {sender}: {text[:60]}")
    await broadcast(msg)


async def broadcast(message: dict):
    """
    CONCURRENCY MODEL - Async Fan-Out:
    asyncio.gather() kirim ke SEMUA klien secara concurrent.
    Tanpa gather = kirim satu per satu = lambat.
    Dengan gather = semua send() jalan bersamaan = cepat.
    """
    if not clients:
        return
    payload = json.dumps(message, ensure_ascii=False)
    await asyncio.gather(
        *[ws.send(payload) for ws in list(clients.keys())],
        return_exceptions=True
    )


async def main():
    log.info("=" * 50)
    log.info("  CHAT SERVER  ws://localhost:8765")
    log.info("  Konsep: Async Event Loop + Synchronization")
    log.info("=" * 50)
    async with websockets.serve(handle_client, "localhost", 8765):
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log.info("Server dihentikan.")
