#!/usr/bin/env python3
"""Writes chart.png: four bars (red, green, blue, yellow) on white, the green
one tallest. Standard library only, so the test image can be rebuilt."""

import struct
import zlib
from pathlib import Path

W, H = 480, 360
BARS = [((220, 40, 40), 120), ((40, 170, 60), 300), ((40, 80, 220), 200), ((235, 200, 30), 70)]


def pixel(x, y):
    for i, (colour, height) in enumerate(BARS):
        left = 48 + i * 104
        if left <= x < left + 72 and H - 30 - height <= y < H - 30:
            return colour
    return (60, 60, 60) if H - 30 <= y < H - 27 else (255, 255, 255)


def chunk(kind, data):
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


rows = b"".join(b"\0" + bytes(c for x in range(W) for c in pixel(x, y)) for y in range(H))
png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))
Path(__file__).with_name("chart.png").write_bytes(png)
