# ffmpeg settings shared by render/ (inside Blender) and prep/ (plain Python). No Blender imports here.

ENCODE = [
    "-c:v",
    "libx264",
    "-crf",
    "14",
    "-g",
    "15",
    "-sc_threshold",
    "0",
    "-bf",
    "0",
    "-pix_fmt",
    "yuv420p",
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-color_range",
    "tv",
    "-movflags",
    "+faststart",
]
TO_YUV = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
CODE_BITS, CODE_SQUARE = 8, 32  # rendered clips; prep/plate/median.py uses 12 bits


def frame_code(x=0, y=0, bits=CODE_BITS):
    """drawbox filters that write the frame number n as `bits` white/black squares at (x, y), MSB first."""
    return ",".join(
        f"drawbox=x={x + CODE_SQUARE * i}:y={y}:w={CODE_SQUARE}:h={CODE_SQUARE}:color=white:t=fill"
        f":enable='mod(trunc(n/{2 ** (bits - 1 - i)}),2)'"
        for i in range(bits)
    )


def read_code(rgb, x, y, bits=CODE_BITS):
    """Frame number from the squares at (x, y) of an RGB picture (numpy array, rows first)."""
    code = 0
    for i in range(bits):
        px = rgb[y + CODE_SQUARE // 2, x + CODE_SQUARE * i + CODE_SQUARE // 2]
        code = code * 2 + (1 if px.mean() > 127 else 0)
    return code
