#!/usr/bin/env python

"""Runtime patches for LeRobot streaming video encoding.

1. 优化帧转换：
   LeRobot 0.6.x 的 ``_CameraEncoderThread.run`` 在编码线程里使用::

       pil_img = Image.fromarray(frame_data)
       video_frame = av.VideoFrame.from_image(pil_img)

   1280x1280 帧上这段在 GIL 下约 10.8 ms/帧，双相机采集时会成为单核瓶颈。
   这里不复制整个 ``run`` 实现，而是在运行时读取当前安装版本 ``run`` 的源码，
   原地把 PIL 中转替换为 ``VideoFrame.from_ndarray(..., format="rgb24")``
   （同尺寸约 4.3 ms/帧），这样对不同 lerobot 小版本的类属性/实现细节都兼容。

2. 提前初始化编码器：
   NVENC(CUDA)/SVT-AV1 在编码器首次 ``avcodec_open2`` 时会耗时 150~400ms，
   且 PyAV 的 ``CodecContext.open`` 在调用 FFmpeg 时持有 GIL，导致录像开始后
   的头几帧主循环被卡住（Record loop is running slower ...）。
   在录制循环开始前调用 ``prepare_streaming_encoder(dataset)``，可以提前启动
   ``StreamingVideoEncoder`` 的线程并把每个相机的编码器 open 好，录制开始后
   首帧编码不再阻塞主循环。

可通过环境变量 ``UF_DISABLE_STREAMING_VIDEO_PATCH=1`` 关闭该 patch。
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import inspect
import logging
import os
import re
import textwrap
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_PATCH_MARKER = "_uf_fast_ndarray_encoder_patch"
_START_PATCH_MARKER = "_uf_start_episode_patch"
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
_CONTAINER_INIT_RE = re.compile(r"^(?P<indent>\s*)container\s*=\s*None\s*$", re.MULTILINE)
_OUTPUT_STREAM_INIT_RE = re.compile(r"^(?P<indent>\s*)output_stream\s*=\s*None\s*$", re.MULTILINE)

# prepare_streaming_encoder() 期间登记的 video_key -> (height, width)
_PREOPEN_SHAPES: dict[str, tuple[int, int]] = {}

# apply_streaming_video_patch() 保存的 StreamingVideoEncoder.start_episode 原函数
_ORIG_START_EPISODE = None


def _transform_run_source(source: str) -> str | None:
    """Return a modified copy of ``_CameraEncoderThread.run`` source, or None.

    Replaces the ``Image.fromarray`` + ``VideoFrame.from_image`` pair (or the
    single-line nested form) with ``VideoFrame.from_ndarray``, and makes
    ``container``/``output_stream`` pick up pre-opened encoder objects when
    available.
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

        if _CONTAINER_INIT_RE.match(stripped):
            indent = _CONTAINER_INIT_RE.match(stripped).group("indent")
            out.append(
                f"{indent}container = getattr(self, \"_uf_preopened_container\", None)" + (newline or "\n")
            )
            i += 1
            continue

        if _OUTPUT_STREAM_INIT_RE.match(stripped):
            indent = _OUTPUT_STREAM_INIT_RE.match(stripped).group("indent")
            out.append(
                f"{indent}output_stream = getattr(self, \"_uf_preopened_stream\", None)" + (newline or "\n")
            )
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


def _shape_to_hw(shape) -> tuple[int, int] | None:
    """Convert dataset feature ``shape`` to ``(height, width)``."""
    if shape is None:
        return None
    shape = tuple(shape)
    if len(shape) == 3:
        if shape[2] in (1, 3, 4):
            return int(shape[0]), int(shape[1])
        if shape[0] in (1, 3, 4):
            return int(shape[1]), int(shape[2])
    elif len(shape) == 2:
        return int(shape[0]), int(shape[1])
    return None


def _find_preopen_shape(thread_obj) -> tuple[int, int] | None:
    """Find the preopen shape registered for this encoder thread."""
    if not _PREOPEN_SHAPES:
        return None
    video_path = getattr(thread_obj, "video_path", None)
    name = Path(str(video_path)).name if video_path else ""
    for key, shape in _PREOPEN_SHAPES.items():
        safe_key = key.replace("/", "_")
        if name == f"{safe_key}_streaming.mp4" or name.startswith(safe_key + "_"):
            return shape
    unique_shapes = set(_PREOPEN_SHAPES.values())
    if len(unique_shapes) == 1:
        return next(iter(unique_shapes))
    return None


def _preopen_encoder_session(thread_obj, shape_hw: tuple[int, int]) -> None:
    """Open the container + codec context before the recording loop starts.

    Runs inside the encoder thread; the expensive ``avcodec_open2`` (NVENC/CUDA
    init) completes before the main loop starts feeding frames.
    """
    import av
    from fractions import Fraction

    height, width = shape_hw
    path = Path(str(thread_obj.video_path))
    container = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        container = av.open(str(path), "w")
        output_stream = container.add_stream(
            thread_obj.video_encoder.vcodec,
            thread_obj.fps,
            options=thread_obj.video_encoder.get_codec_options(
                getattr(thread_obj, "encoder_threads", None), as_strings=True
            ),
        )
        output_stream.pix_fmt = thread_obj.video_encoder.pix_fmt
        output_stream.width = width
        output_stream.height = height
        output_stream.time_base = Fraction(1, thread_obj.fps)
        # PyAV 的 CodecContext.open 持有 GIL，提前在这里完成初始化
        output_stream.codec_context.open()
        thread_obj._uf_preopened_container = container
        thread_obj._uf_preopened_stream = output_stream
    except Exception as exc:
        logger.warning("Failed to pre-open video encoder for %s: %s", path, exc)
        if container is not None:
            with contextlib.suppress(Exception):
                container.close()


def _install_encoder_thread_patch(encoder_cls, base_run, preopen_supported: bool) -> None:
    """Wrap ``__init__``/``run`` to optionally pre-open the codec session."""

    def _uf_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if not preopen_supported:
            return
        shape_hw = _find_preopen_shape(self)
        if shape_hw is not None:
            self._uf_preopen_shape = shape_hw
            self._uf_preopen_ready = threading.Event()

    def _uf_run(self):
        shape_hw = getattr(self, "_uf_preopen_shape", None)
        try:
            if shape_hw is not None:
                _preopen_encoder_session(self, shape_hw)
        finally:
            ready = getattr(self, "_uf_preopen_ready", None)
            if ready is not None:
                ready.set()
        return base_run(self)

    orig_init = encoder_cls.__init__
    encoder_cls.__init__ = _uf_init
    encoder_cls.run = _uf_run


def apply_streaming_video_patch() -> bool:
    """Patch ``lerobot.datasets.video_utils`` streaming encoder in-place.

    Returns True if the patch is (already) applied, False if skipped.
    """
    global _ORIG_START_EPISODE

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

    supports_preopen = bool(
        _CONTAINER_INIT_RE.search(original_source) and _OUTPUT_STREAM_INIT_RE.search(original_source)
    )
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
        base_run = namespace.pop("_uf_patched_run", None)
    except Exception as exc:
        namespace.pop("_uf_patched_run", None)
        logger.warning("Skip streaming video patch: failed to compile patched run (%s)", exc)
        return False

    if base_run is None:
        return False

    _install_encoder_thread_patch(encoder_cls, base_run, supports_preopen)
    setattr(encoder_cls, _PATCH_MARKER, True)

    # 让 start_episode 在 prepare_streaming_encoder() 预启动后被首次 add_frame 跳过
    streaming_cls = getattr(video_utils, "StreamingVideoEncoder", None)
    if streaming_cls is not None and not getattr(streaming_cls, _START_PATCH_MARKER, False):
        orig_start = streaming_cls.start_episode

        def _uf_start_episode(self, *args, **kwargs):
            if getattr(self, "_uf_skip_next_start", False):
                self._uf_skip_next_start = False
                return None
            return orig_start(self, *args, **kwargs)

        streaming_cls.start_episode = _uf_start_episode
        setattr(streaming_cls, _START_PATCH_MARKER, True)
        _ORIG_START_EPISODE = orig_start

    logger.info(
        "Patched lerobot %s _CameraEncoderThread.run: "
        "VideoFrame.from_ndarray instead of PIL/from_image.",
        _lerobot_version() or "unknown",
    )
    return True


def prepare_streaming_encoder(dataset) -> bool:
    """Pre-start streaming encoder threads and initialize codecs before recording.

    Call this right before ``record_loop()`` so the one-time encoder open cost
    (NVENC/CUDA ~150-400ms, holding the GIL) does not stall the first frames of
    the recording loop. The first ``add_frame()`` call will detect the already
    running episode and skip its own ``start_episode()``.
    """
    if os.environ.get(_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    orig_start = _ORIG_START_EPISODE
    if orig_start is None:
        return False

    writer = getattr(dataset, "writer", None)
    streaming_encoder = getattr(writer, "_streaming_encoder", None)
    if streaming_encoder is None:
        return False

    meta = getattr(dataset, "meta", None)
    video_keys = list(getattr(meta, "video_keys", []) or [])
    if not video_keys:
        return False

    if getattr(streaming_encoder, "_episode_active", False):
        if getattr(streaming_encoder, "_uf_skip_next_start", False):
            # 上一次只是预启动但未真正开始采集，清理掉
            streaming_encoder._uf_skip_next_start = False
            with contextlib.suppress(Exception):
                streaming_encoder.cancel_episode()
        else:
            return False

    root = getattr(dataset, "root", None)
    if root is None:
        root = getattr(writer, "_root", None)
    if root is None:
        return False

    features = getattr(meta, "features", {}) or {}
    shapes: dict[str, tuple[int, int]] = {}
    for key in video_keys:
        hw = _shape_to_hw(features.get(key, {}).get("shape"))
        if hw is not None:
            shapes[key] = hw
    depth_keys = list(getattr(meta, "depth_keys", []) or [])

    _PREOPEN_SHAPES.clear()
    _PREOPEN_SHAPES.update(shapes)
    streaming_encoder._uf_skip_next_start = True
    try:
        try:
            orig_start(streaming_encoder, video_keys, root, depth_keys)
        except TypeError:
            orig_start(
                streaming_encoder,
                video_keys=video_keys,
                temp_dir=root,
                depth_video_keys=depth_keys,
            )
        # 等待所有编码线程完成 codec 预初始化
        for thread in getattr(streaming_encoder, "_threads", {}).values():
            ready = getattr(thread, "_uf_preopen_ready", None)
            if ready is not None:
                ready.wait(timeout=10.0)
        return True
    except Exception as exc:
        logger.warning("Failed to pre-start streaming video encoder: %s", exc)
        streaming_encoder._uf_skip_next_start = False
        with contextlib.suppress(Exception):
            streaming_encoder.cancel_episode()
        return False
    finally:
        _PREOPEN_SHAPES.clear()
