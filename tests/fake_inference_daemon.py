#!/usr/bin/env python3
import base64
import sys

sys.stdout.buffer.write(b"READY\r\n")
sys.stdout.buffer.flush()
for line in sys.stdin:
    if not line.startswith("BEGIN\t"):
        print("ERROR\t" + base64.b64encode(b"expected BEGIN").decode("ascii"), flush=True)
        continue
    fields = line.rstrip("\n").split("\t")
    if len(fields) != 8:
        print("ERROR\t" + base64.b64encode(b"bad header").decode("ascii"), flush=True)
        continue
    messages = []
    ended = False
    for record in sys.stdin:
        if record.rstrip("\n") == "END":
            ended = True
            break
        parts = record.rstrip("\n").split("\t")
        if len(parts) == 3 and parts[0] == "MSG":
            messages.append((parts[1], base64.b64decode(parts[2]).decode("utf-8")))
    if not ended:
        break
    response = "fake response"
    print("PREFILL_DONE", flush=True)
    print("CHUNK\t" + base64.b64encode(response.encode("utf-8")).decode("ascii"), flush=True)
    # One UTF-8 code point is deliberately split across separate token chunks.
    print("CHUNK\t" + base64.b64encode(b"\xc3").decode("ascii"), flush=True)
    print("CHUNK\t" + base64.b64encode(b"\xa9").decode("ascii"), flush=True)
    print("DONE\tstop\t3\t5\t12.5\t20.5", flush=True)
