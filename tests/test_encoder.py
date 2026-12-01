import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


HELPERS = Path(__file__).parents[1] / "helpers"
sys.path.insert(0, str(HELPERS))
SPEC = importlib.util.spec_from_file_location("video_use_encoder", HELPERS / "encoder.py")
assert SPEC and SPEC.loader
encoder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(encoder)

RENDER_SPEC = importlib.util.spec_from_file_location("video_use_render_enc", HELPERS / "render.py")
assert RENDER_SPEC and RENDER_SPEC.loader
render = importlib.util.module_from_spec(RENDER_SPEC)
RENDER_SPEC.loader.exec_module(render)

SW = ["-c:v", "libx264", "-preset", "fast", "-crf", "20"]


def policy(platform: str, available: bool, env: str | None, module=encoder):
    """Patch platform, encoder availability and VIDEO_ENCODER for one test."""
    environ = {k: v for k, v in os.environ.items() if k != "VIDEO_ENCODER"}
    if env is not None:
        environ["VIDEO_ENCODER"] = env
    return (
        patch.object(module.sys, "platform", platform),
        patch.object(module, "hardware_available", return_value=available),
        patch.dict(os.environ, environ, clear=True),
    )


class LevelTests(unittest.TestCase):
    """VideoToolbox's own level choice is too low at 60 fps (4.1 for 1080p60, 5.1 for 2160p60)."""

    def test_levels_fit_frame_rate_and_size(self):
        cases = [
            ((3840, 2160, "60/1", 80), "5.2"), ((3840, 2160, "30/1", 50), "5.1"),
            ((1920, 1080, "60/1", 30), "4.2"), ((1920, 1080, "30/1", 20), "4.0"),
            ((1280, 720, "30/1", 10), "3.1"), ((1920, 1080, "30000/1001", 20), "4.0"),
        ]
        for (w, h, fps, mbps), want in cases:
            with self.subTest(w=w, h=h, fps=fps):
                self.assertEqual(encoder.h264_level(w, h, fps, mbps), want)

    def test_bitrate_raises_the_level(self):
        self.assertEqual(encoder.h264_level(1920, 1080, "30/1", 40), "4.1")

    def test_2160p60_hardware_args_name_level_5_2(self):
        with patch.object(encoder, "use_hardware", return_value=True):
            args = encoder.video_codec_args([], width=3840, height=2160, fps="60/1")
        self.assertEqual(args[args.index("-level") + 1], "5.2")


class PolicyTests(unittest.TestCase):
    def _args(self, platform, available, env, **kw):
        a, b, c = policy(platform, available, env)
        with a, b, c:
            return encoder.video_codec_args(
                SW, width=kw.get("w", 1920), height=kw.get("h", 1080),
                fps=kw.get("fps", "30/1"), tier=kw.get("tier", "final"),
            )

    def test_macos_with_videotoolbox_uses_hardware(self):
        self.assertEqual(
            self._args("darwin", True, None),
            ["-c:v", "h264_videotoolbox", "-b:v", "20M", "-profile:v", "high", "-level", "4.0", "-allow_sw", "0"],
        )

    def test_auto_is_the_default(self):
        self.assertEqual(self._args("darwin", True, "auto"), self._args("darwin", True, None))

    def test_linux_and_windows_keep_libx264_args_exactly(self):
        for platform in ("linux", "win32"):
            with self.subTest(platform=platform):
                self.assertEqual(self._args(platform, True, None), SW)

    def test_macos_without_videotoolbox_keeps_libx264(self):
        self.assertEqual(self._args("darwin", False, None), SW)

    def test_sw_override_on_macos(self):
        self.assertEqual(self._args("darwin", True, "sw"), SW)

    def test_hw_override_without_encoder_fails_loudly(self):
        with self.assertRaises(RuntimeError):
            self._args("linux", False, "hw")

    def test_invalid_override_is_rejected(self):
        with self.assertRaises(ValueError):
            self._args("darwin", True, "gpu")

    def test_software_path_returns_a_copy(self):
        out = self._args("linux", False, None)
        out.append("x")
        self.assertEqual(len(SW), 6)


class LadderTests(unittest.TestCase):
    def test_final_ladder(self):
        cases = {
            (3840, 2160, "60/1"): "80M",
            (3840, 2160, "30/1"): "50M",
            (2560, 1440, "60/1"): "40M",
            (1920, 1080, "60/1"): "30M",
            (1920, 1080, "30/1"): "20M",
            (1920, 1080, "30000/1001"): "20M",
            (1920, 1080, "24/1"): "20M",
            (1080, 1920, "30/1"): "20M",
            (1080, 1920, "60/1"): "30M",
            (1080, 1080, "30/1"): "20M",
            (1280, 720, "30/1"): "10M",
            (1280, 720, "60/1"): "10M",
        }
        for (w, h, fps), want in cases.items():
            with self.subTest(w=w, h=h, fps=fps):
                self.assertEqual(encoder.bitrate(w, h, fps), want)

    def test_preview_takes_half(self):
        self.assertEqual(encoder.bitrate(1920, 1080, "30/1", "preview"), "10M")
        self.assertEqual(encoder.bitrate(3840, 2160, "60/1", "preview"), "40M")


class DraftTierTests(unittest.TestCase):
    def test_draft_keeps_libx264_even_on_macos(self):
        a, b, c = policy("darwin", True, None)
        with a, b, c, patch.object(encoder, "probe_video") as probe:
            self.assertEqual(
                encoder.video_codec_args(SW, width=1280, height=720, fps="30/1", tier="draft"), SW
            )
            self.assertEqual(encoder.video_codec_args_for(Path("x.mp4"), SW, tier="draft"), SW)
        probe.assert_not_called()


class ProbeOnlyOnHardwareTests(unittest.TestCase):
    def test_software_path_skips_ffprobe(self):
        a, b, c = policy("linux", False, None)
        with a, b, c, patch.object(encoder, "probe_video") as probe:
            self.assertEqual(encoder.video_codec_args_for(Path("x.mp4"), SW), SW)
        probe.assert_not_called()

    def test_hardware_path_sizes_from_probe(self):
        a, b, c = policy("darwin", True, None)
        with a, b, c, patch.object(encoder, "probe_video", return_value=(3840, 2160, "60/1")):
            args = encoder.video_codec_args_for(Path("x.mp4"), SW)
        self.assertEqual(args[args.index("-b:v") + 1], "80M")


class ExtractSegmentCommandTests(unittest.TestCase):
    """extract_segment builds the same video args for every segment of a tier."""

    def _cmd(self, platform, available, draft=False, preview=False, portrait=False):
        # render imported its own copy of encoder; patch that copy.
        enc = sys.modules["encoder"]
        a, b, c = policy(platform, available, None, module=enc)
        with (
            a, b, c,
            patch.object(render, "is_portrait_source", return_value=portrait),
            patch.object(render, "is_hdr_source", return_value=False),
            patch.object(render.subprocess, "run") as run,
            patch.object(Path, "mkdir"),
        ):
            render.extract_segment(
                Path("src.mp4"), 1.0, 2.0, "", Path("/tmp/out/seg.mp4"),
                preview=preview, draft=draft, rate="30/1",
            )
        return run.call_args.args[0]

    def test_linux_final_is_unchanged_libx264(self):
        cmd = self._cmd("linux", False)
        i = cmd.index("-c:v")
        self.assertEqual(cmd[i:i + 8], ["-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p"])

    def test_linux_draft_is_unchanged_libx264(self):
        cmd = self._cmd("linux", False, draft=True)
        i = cmd.index("-c:v")
        self.assertEqual(cmd[i:i + 6], ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "28"])

    def test_macos_final_uses_videotoolbox_with_yuv420p_and_faststart(self):
        cmd = self._cmd("darwin", True)
        i = cmd.index("-c:v")
        self.assertEqual(
            cmd[i:i + 12],
            ["-c:v", "h264_videotoolbox", "-b:v", "20M", "-profile:v", "high", "-level", "4.0",
             "-allow_sw", "0", "-pix_fmt", "yuv420p"],
        )
        self.assertIn("+faststart", cmd)

    def test_macos_draft_stays_libx264_ultrafast(self):
        cmd = self._cmd("darwin", True, draft=True)
        i = cmd.index("-c:v")
        self.assertEqual(cmd[i:i + 6], ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "28"])

    def test_macos_preview_halves_bitrate(self):
        cmd = self._cmd("darwin", True, preview=True)
        self.assertEqual(cmd[cmd.index("-c:v") + 1], "h264_videotoolbox")
        self.assertEqual(cmd[cmd.index("-b:v") + 1], "10M")

    def test_macos_vertical(self):
        vertical = self._cmd("darwin", True, portrait=True)
        self.assertEqual(vertical[vertical.index("-b:v") + 1], "20M")


if __name__ == "__main__":
    unittest.main()
