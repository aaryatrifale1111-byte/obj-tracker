"""
Tiny test listener for SpacecraftTracker's tracking data sender.

    python udp_listener.py            (listens on 127.0.0.1:5005)
    python udp_listener.py 6000       (another port)

Prints every JSON message it receives. Stop with Ctrl+C.
Standard library only, so it runs on any PC with Python.
"""

import json
import socket
import sys

HOST = "127.0.0.1"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5005

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((HOST, PORT))
sock.settimeout(1.0)          # wake up regularly so Ctrl+C works on Windows
print(f"Listening on {HOST}:{PORT} ... (Ctrl+C to stop)", flush=True)

try:
    while True:
        try:
            data, sender = sock.recvfrom(65535)
        except socket.timeout:
            continue
        try:
            msg = json.loads(data.decode("utf-8"))
        except ValueError:
            print("not JSON:", data[:200], flush=True)
            continue
        if msg.get("valid"):
            print(
                f"frame {msg['frame']:>6}  id {msg['id']}  "
                f"cx {msg['cx']:8.1f}  cy {msg['cy']:8.1f}  "
                f"sharp {msg['sharp']:10.2f}  area {msg['area']:>8}  "
                f"({msg['w']}x{msg['h']})",
                flush=True,
            )
        else:
            print(f"frame {msg['frame']:>6}  no target (valid=false)", flush=True)
        print("   raw:", json.dumps(msg), flush=True)
except KeyboardInterrupt:
    print("stopped")
