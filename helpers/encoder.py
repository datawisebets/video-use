"""Pick the video encoder for delivery encodes.

On macOS with h264_videotoolbox available, encodes go to Apple's hardware
Media Engine at a bitrate from LADDER. Everywhere else the caller's own
libx264 args are returned unchanged, so behaviour off macOS does not change.

VIDEO_ENCODER=hw|sw|auto (default auto) overrides the choice. CLIs map their
--sw flag to VIDEO_ENCODER=sw.

Lossless intermediates, stream copies, stills and audio do not go through here.

    from encoder import video_codec_args  # same directory
    cmd += video_codec_args(["-c:v", "libx264", "-preset", "fast", "-crf", "18"],
                            width=1920, height=1080, fps="30/1")
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

HW_ENCODER = "h264_videotoolbox"

# Final-tier bitrate in Mbps, keyed by size class, then (<=30 fps, >30 fps).
# 1080 covers 1920x1080 and 1080x1920 vertical. 1440p30 is interpolated.
LADDER = {
    2160: (50, 80),
    1440: (25, 40),
    1080: (20, 30),
    720: (10, 10),
}

# Preview encodes run at about half the final bitrate. Draft encodes stay on
# libx264 ultrafast: on an M5 Pro a 30 s 1080p60 to 720p draft took 2.4-3.1 s
# with ultrafast and 3.8 s with VideoToolbox.
TIER_SCALE = {"final": 1.0, "preview": 0.5}


@functools.lru_cache(maxsize=1)
def hardware_available() -> bool:
    """True when ffmpeg lists h264_videotoolbox."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return HW_ENCODER in out.stdout


def use_hardware() -> bool:
    """Apply VIDEO_ENCODER (hw|sw|auto) to this platform."""
    choice = os.environ.get("VIDEO_ENCODER", "auto").strip().lower() or "auto"
    if choice not in ("hw", "sw", "auto"):
        raise ValueError(f"VIDEO_ENCODER must be hw, sw or auto, not {choice!r}")
    if choice == "sw":
        return False
    available = sys.platform == "darwin" and hardware_available()
    if choice == "hw" and not available:
        raise RuntimeError(
            f"VIDEO_ENCODER=hw needs macOS and an ffmpeg that lists {HW_ENCODER}"
        )
    return available


def size_class(width: int, height: int) -> int:
    """Map output dimensions to a ladder row, by short or long side."""
    short, long = sorted((width, height))
    for cls, min_short, min_long in ((2160, 2160, 3840), (1440, 1440, 2560), (1080, 1080, 1920)):
        if short >= min_short or long >= min_long:
            return cls
    return 720


def bitrate(width: int, height: int, fps: str | float, tier: str = "final") -> str:
    """Ladder bitrate for an output, e.g. '20M'."""
    low, high = LADDER[size_class(width, height)]
    mbps = high if Fraction(str(fps)) > 31 else low
    return f"{max(1, round(mbps * TIER_SCALE[tier]))}M"


# H.264 High-profile levels: (name, max macroblocks/s, max macroblocks per frame, max bitrate in Mbps).
# VideoToolbox picks its own level when none is given, and picks too low for 60 fps: 4.1 for 1080p60 (needs 4.2)
# and 5.1 for 2160p60 (needs 5.2), so its streams break their own level limits. Always name the level.
H264_LEVELS = [
    ("3.1", 108_000, 3_600, 17.5), ("3.2", 216_000, 5_120, 25), ("4.0", 245_760, 8_192, 25),
    ("4.1", 245_760, 8_192, 62.5), ("4.2", 522_240, 8_704, 62.5), ("5.0", 589_824, 22_080, 168.75),
    ("5.1", 983_040, 36_864, 300), ("5.2", 2_073_600, 36_864, 300),
]


def h264_level(width: int, height: int, fps: str | float, mbps: float) -> str:
    """Lowest H.264 High level that fits the frame size, macroblock rate and bitrate, e.g. '5.2' for 2160p60."""
    frame_mbs = -(-width // 16) * -(-height // 16)
    rate = frame_mbs * float(Fraction(str(fps)))
    for name, max_rate, max_frame, max_mbps in H264_LEVELS:
        if frame_mbs <= max_frame and rate <= max_rate and mbps <= max_mbps:
            return name
    return H264_LEVELS[-1][0]


def video_codec_args(
    sw_args: list[str],
    *,
    width: int,
    height: int,
    fps: str | float,
    tier: str = "final",
) -> list[str]:
    """Return the -c:v args for one encode.

    `sw_args` is the caller's libx264 args, returned as-is for the draft tier
    and whenever the software path is chosen. Callers keep their own
    -pix_fmt yuv420p, which makes ffmpeg convert the filter graph output to
    yuv420p for either encoder.
    """
    if tier == "draft" or not use_hardware():
        return list(sw_args)
    rate = bitrate(width, height, fps, tier)
    return [
        "-c:v", HW_ENCODER,
        "-b:v", rate,
        "-profile:v", "high",
        "-level", h264_level(width, height, fps, float(rate.rstrip("M"))),
        "-allow_sw", "0",
    ]


def probe_video(path: Path) -> tuple[int, int, str]:
    """Coded width, height and average frame rate of the first video stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    stream = json.loads(out.stdout)["streams"][0]
    rate = stream.get("avg_frame_rate")
    if not rate or rate == "0/0":
        rate = stream.get("r_frame_rate") or "30/1"
    return int(stream["width"]), int(stream["height"]), rate


def video_codec_args_for(source: Path, sw_args: list[str], tier: str = "final") -> list[str]:
    """video_codec_args sized from a file that keeps its dimensions and rate.

    Probes only on the hardware path, so the software path runs no extra ffprobe.
    """
    if tier == "draft" or not use_hardware():
        return list(sw_args)
    width, height, fps = probe_video(source)
    return video_codec_args(sw_args, width=width, height=height, fps=fps, tier=tier)
