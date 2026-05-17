"""
client.py - WebSocket Chat Client
Cara jalankan (buka beberapa terminal):
    python client.py
    python client.py   (terminal lain)
    python client.py   (terminal lain lagi)
"""

import asyncio
import websockets
import json
import sys
import time


async def receive_messages(websocket):
    """Coroutine: terus-menerus terima dan tampilkan pesan dari server."""
    try:
        async for raw in websocket:
            msg = json.loads(raw)
            ts = time.strftime("%H:%M:%S", time.localtime(msg.get("ts", time.time())))

            if msg["type"] == "system":
                print(f"\n  [{ts}] ** {msg['text']} ** (online: {msg.get('online',0)})")
            elif msg["type"] == "chat":
                seq = msg.get("seq", "?")
                print(f"\n  [{ts}][seq={seq}] {msg['from']}: {msg['text']}")

            print("  Pesan: ", end="", flush=True)
    except websockets.exceptions.ConnectionClosed:
        print("\n  [Koneksi ke server terputus]")


async def send_messages(websocket):
    """Coroutine: baca input keyboard dan kirim ke server."""
    loop = asyncio.get_event_loop()
    while True:
        # Baca input secara async agar tidak blokir receive
        text = await loop.run_in_executor(None, input, "")
        text = text.strip()
        if not text:
            continue
        if text.lower() in ("/quit", "/exit", "/q"):
            print("  Keluar dari chat...")
            break
        await websocket.send(json.dumps({"text": text}))


async def main():
    uri = "ws://localhost:8765"

    print("=" * 50)
    print("  CHAT CLIENT")
    print(f"  Menghubungkan ke {uri} ...")
    print("=" * 50)

    username = input("  Masukkan username: ").strip()
    if not username:
        username = f"User_{int(time.time()) % 9999}"

    try:
        async with websockets.connect(uri) as websocket:
            # Kirim registrasi
            await websocket.send(json.dumps({"username": username}))
            print(f"\n  Terhubung sebagai '{username}'")
            print("  Ketik pesan lalu Enter. Ketik /quit untuk keluar.\n")
            print("  Pesan: ", end="", flush=True)

            # Jalankan send dan receive secara concurrent (async concurrency)
            done, pending = await asyncio.wait(
                [
                    asyncio.create_task(receive_messages(websocket)),
                    asyncio.create_task(send_messages(websocket))
                ],
                return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()

    except ConnectionRefusedError:
        print(f"\n  ERROR: Tidak bisa terhubung ke {uri}")
        print("  Pastikan server.py sudah dijalankan terlebih dahulu.")
    except KeyboardInterrupt:
        print("\n  Chat dihentikan.")


if __name__ == "__main__":
    asyncio.run(main())
