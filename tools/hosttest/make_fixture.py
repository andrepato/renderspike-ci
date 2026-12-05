#!/usr/bin/env python3
"""Generate fixtures/still-6x4.png — a fixture in the app's own
saved-still format (PNG, 8-bit RGB, colour type 2: exactly what
GalleryStore.saveImage writes via ImageUtil.pngData).

The IDAT is written with zlib level 0 (stored blocks) and filter-0
rows so the Swift host suite can decode the fixture with a minimal
reader (no inflate on the Linux host). The file is a conforming
PNG — verified below with PIL, an independent decoder.

Pixel pattern (must match the host test's expectation):
  r = (x*37 + y*11) % 256
  g = (x*3  + y*53) % 256
  b = (x*91 + y*7 ) % 256
"""
import binascii
import struct
import zlib
from pathlib import Path

W, H = 6, 4


def px(x, y):
    return ((x * 37 + y * 11) % 256, (x * 3 + y * 53) % 256, (x * 91 + y * 7) % 256)


def chunk(typ, data):
    return struct.pack(">I", len(data)) + typ + data + struct.pack(">I", binascii.crc32(typ + data) & 0xFFFFFFFF)


raw = b"".join(b"\x00" + b"".join(bytes(px(x, y)) for x in range(W)) for y in range(H))
png = (b"\x89PNG\r\n\x1a\n"
       + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(raw, level=0))
       + chunk(b"IEND", b""))

out = Path(__file__).parent / "fixtures" / "still-6x4.png"
out.parent.mkdir(exist_ok=True)
out.write_bytes(png)

# Independent verification: PIL must decode it back to the pattern.
from PIL import Image
img = Image.open(out)
assert img.format == "PNG" and img.size == (W, H) and img.mode == "RGB", (img.format, img.size, img.mode)
for y in range(H):
    for x in range(W):
        assert img.getpixel((x, y)) == px(x, y), (x, y, img.getpixel((x, y)), px(x, y))
print(f"fixture OK: {out} ({len(png)} bytes), PIL-verified {W}x{H} RGB pattern")
