# ffmpeg settings shared by render/ (inside Blender) and prep/ (plain Python). No Blender imports here.

ENCODE = ["-c:v", "libx264", "-crf", "14", "-g", "15", "-sc_threshold", "0", "-bf", "0",
          "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
          "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart"]
TO_YUV = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
CODE_BITS, CODE_SQUARE = 8, 32


def frame_code(x=0, y=0):
    """drawbox filters that write the frame number n as 8 white/black squares at (x, y), MSB first."""
    return ",".join(f"drawbox=x={x + CODE_SQUARE * i}:y={y}:w={CODE_SQUARE}:h={CODE_SQUARE}:color=white:t=fill"
                    f":enable='mod(trunc(n/{2 ** (CODE_BITS - 1 - i)}),2)'" for i in range(CODE_BITS))


def read_code(rgb, x, y):
    """Frame number from the squares at (x, y) of an RGB picture (numpy array, rows first)."""
    code = 0
    for i in range(CODE_BITS):
        px = rgb[y + CODE_SQUARE // 2, x + CODE_SQUARE * i + CODE_SQUARE // 2]
        code = code * 2 + (1 if px.mean() > 127 else 0)
    return code
