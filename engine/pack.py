"""Packs policy.bin + critic.bin into the browser's model.bin (16-bit weights).
Usage: pack.py <run dir> <output file>"""
import array
import struct
import sys


def pack(path):
    data = open(path, "rb").read()
    out = bytearray(data[:24])
    w = array.array("f", data[24:])
    for i in range(0, len(w), 512):
        block = w[i:i + 512]
        if not any(block):  # inputs that never occur
            out += struct.pack("<f", 0)
            continue
        scale = max(max(block), -min(block)) / 32767
        out += struct.pack("<f", scale)
        out += array.array("h", [round(x / scale) for x in block]).tobytes()
    return out


run, target = sys.argv[1:]
with open(target, "wb") as f:
    f.write(pack(f"{run}/policy.bin") + pack(f"{run}/critic.bin"))
