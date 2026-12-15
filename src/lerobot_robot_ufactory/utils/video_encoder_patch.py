#!/usr/bin/env python

"""Runtime patches for LeRobot streaming video encoding.

LeRobot 0.6.x 的 ``_CameraEncoderThread.run`` 在编码线程里使用::

    pil_img = Image.fromarray(frame_data)
    video_frame = av.VideoFrame.from_image(pil_img)

1280x1280 帧上这段在 GIL 下约 10.8 ms/帧，双相机采集时会成为单核瓶颈。
这里不复制整个 ``run`` 实现，而是在运行时读取当前安装版本 ``run`` 的源码，
原地把 PIL 中转替换为 ``VideoFrame.from_ndarray(..., format="rgb24")``
（同尺寸约 4.3 ms/帧），这样对不同 lerobot 小版本的类属性/实现细节都兼容。

可通过环境变量 ``UF_DISABLE_STREAMING_VIDEO_PATCH=1`` 关闭该 patch。
"""

from __future__ import annotations

import importlib.metadata
import inspect
import logging
import os
import re
import textwrap

logger = logging.getLogger(__name__)

_PATCH_MARKER = "_uf_fast_ndarray_encoder_patch"
_DISABLE_ENV = "UF_DISABLE_STREAMING_VIDEO_PATCH"

_IMG_FROMARRAY_RE = re.compile(
    r"^(?P<indent>\s*)(?P<var>\w+)\s*=\s*Image\.fromarray\((?P<src>[^()]+)\)\s*$"
)
_VIDEO_FROM_IMAGE_RE = re.compile(
    r"^(?P<indent>\s*)(?P<var>\w+)\s*=\s*(?P<cls>(?:av\.)?(?:video\.frame\.)?VideoFrame)\.from_image\("
    r"(?P<arg>\w+)\s*(?:,[^)]*)?\)\s*$"
)
_SINGLE_LINE_RE = re.compile(
    r"^(?P<indent>\s*)(?P<var>\w+)\s*=\s*(?P<cls>(?:av\.)?(?:video\.frame\.)?VideoFrame)\.from_image\("
    r"Image\.fromarray\((?P<src>[^()]+)\)\s*(?:,[^)]*)?\)\s*$"
)


def _transform_run_source(source: str) -> str | None:
    """Return a modified copy of ``_CameraEncoderThread.run`` source, or None.

    Replaces the ``Image.fromarray`` + ``VideoFrame.from_image`` pair (or the
    single-line nested form) with ``VideoFrame.from_ndarray``.
    """
    src = textwrap.dedent(source)
    src, renamed = re.subn(
        r"^(\s*)def\s+run\s*\(", r"\1def _uf_patched_run(", src, count=1, flags=re.MULTILINE
    )
    if renamed != 1:
        return None

    lines = src.splitlines(keepends=True)
    out: list[str] = []
    replaced = False
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.rstrip("\r\n")
        newline = raw[len(stripped):]

        m_img = _IMG_FROMARRAY_RE.match(stripped)
        if m_img and i + 1 < len(lines):
            next_raw = lines[i + 1]
            m_vid = _VIDEO_FROM_IMAGE_RE.match(next_raw.rstrip("\r\n"))
            if m_vid and m_img.group("var") == m_vid.group("arg"):
                indent = m_img.group("indent")
                out.append(
                    f"{indent}{m_vid.group('var')} = {m_vid.group('cls')}.from_ndarray("
                    f"np.ascontiguousarray({m_img.group('src').strip()}), format=\"rgb24\")"
                    + (newline or "\n")
                )
                replaced = True
                i += 2
                continue

        m_single = _SINGLE_LINE_RE.match(stripped)
        if m_single:
            indent = m_single.group("indent")
            out.append(
                f"{indent}{m_single.group('var')} = {m_single.group('cls')}.from_ndarray("
                f"np.ascontiguousarray({m_single.group('src').strip()}), format=\"rgb24\")"
                + (newline or "\n")
            )
            replaced = True
            i += 1
            continue

        out.append(raw)
        i += 1

    if not replaced:
        return None
    return "".join(out)


def _lerobot_version() -> str:
    try:
        return importlib.metadata.version("lerobot")
    except Exception:
        return ""


def apply_streaming_video_patch() -> bool:
    """Patch ``lerobot.datasets.video_utils._CameraEncoderThread.run`` in-place.

    Returns True if the patch is (already) applied, False if skipped.
    """
    if os.environ.get(_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
        return False

    try:
        import lerobot.datasets.video_utils as video_utils
    except Exception as exc:  # lerobot/dataset extras not installed, etc.
        logger.debug("Skip streaming video patch: cannot import video_utils (%s)", exc)
        return False

    encoder_cls = getattr(video_utils, "_CameraEncoderThread", None)
    if encoder_cls is None:
        logger.debug("Skip streaming video patch: _CameraEncoderThread not found.")
        return False
    if getattr(encoder_cls, _PATCH_MARKER, False):
        return True

    try:
        original_source = inspect.getsource(encoder_cls.run)
    except Exception as exc:
        logger.warning("Skip streaming video patch: cannot read _CameraEncoderThread.run source (%s)", exc)
        return False

    if "Image.fromarray" not in original_source or "from_image" not in original_source:
        # 上游已经改用 from_ndarray 或实现结构发生变化，不覆盖。
        logger.info(
            "Skip streaming video patch: lerobot %s no longer uses the PIL/from_image encoder path.",
            _lerobot_version() or "unknown",
        )
        return False

    patched_source = _transform_run_source(original_source)
    if patched_source is None:
        logger.warning(
            "Skip streaming video patch: cannot match the Image.fromarray/VideoFrame.from_image pattern "
            "in _CameraEncoderThread.run (lerobot %s).",
            _lerobot_version() or "unknown",
        )
        return False

    namespace = video_utils.__dict__
    try:
        code = compile(patched_source, inspect.getsourcefile(encoder_cls) or "<patched run>", "exec")
        exec(code, namespace)
        new_run = namespace.pop("_uf_patched_run", None)
    except Exception as exc:
        namespace.pop("_uf_patched_run", None)
        logger.warning("Skip streaming video patch: failed to compile patched run (%s)", exc)
        return False

    if new_run is None:
        return False

    encoder_cls.run = new_run
    setattr(encoder_cls, _PATCH_MARKER, True)
    logger.info(
        "Patched lerobot %s _CameraEncoderThread.run: "
        "VideoFrame.from_ndarray instead of PIL/from_image.",
        _lerobot_version() or "unknown",
    )
    return True
