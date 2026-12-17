# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Provides the UmiCamera class for capturing frames from XVisio vSLAM cameras.

Note: the XVisio color stream resolution/framerate are fixed by the camera SDK
(1280x1280 at camera native fps) and cannot be changed via UmiCamera's config.
If width/height are configured to a different size, the captured frame is
resized in the background capture thread before being returned; fps is used as
a polling hint.
"""

import logging
import threading
import time
from typing import Any
from lerobot.cameras.camera import Camera
from .configuration_umi import UmiCameraConfig
from lerobot.cameras.configs import ColorMode
from lerobot.cameras.utils import get_cv2_rotation


logger = logging.getLogger(__name__)


class UmiCamera(Camera):
    def __init__(self, config: UmiCameraConfig):
        """
        Initializes the UmiCamera instance.

        The XVisio SDK device is opened in ``connect()`` so merely constructing
        a robot/camera config does not start a hardware stream.
        """

        super().__init__(config)

        self.config = config
        self.serial_number = self.config.serial_number

        self.fps = config.fps if config.fps else 30
        self.width = config.width if config.width else 1280
        self.height = config.height if config.height else 1280
        self.color_mode = config.color_mode
        self.use_depth = config.use_depth
        self.warmup_s = config.warmup_s
        self.rotation: int | None = get_cv2_rotation(config.rotation)

        self.last_frame = None
        self.xvlib = None
        self._is_connected = False
        self._resize_warned = False

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._frame_ready = threading.Event()
        self._capture_thread: threading.Thread | None = None

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.serial_number})"

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        return []

    def connect(self, warmup: bool = True) -> None:
        if self._is_connected:
            return
        from lerobot_robot_ufactory.devices.umi.xvlib import XVLib

        self.xvlib = XVLib(self.serial_number)
        try:
            ret = self.xvlib.xv_color_camera_init()
            if ret is False:
                raise RuntimeError(f"{self}: xv_color_camera_init() failed")
        except Exception:
            try:
                self.xvlib.xv_uninit()
            except Exception:
                pass
            try:
                self.xvlib.instance_id = -1  # avoid double-uninit in XVLib.__del__
            except Exception:
                pass
            self.xvlib = None
            raise

        self._is_connected = True
        self._resize_warned = False
        self._stop_event.clear()
        self._frame_ready.clear()
        with self._lock:
            self.last_frame = None
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name=f"UmiCamera-{self.serial_number}",
            daemon=True,
        )
        self._capture_thread.start()

        if warmup:
            start_time = time.monotonic()
            while time.monotonic() - start_time < self.warmup_s:
                time.sleep(0.1)

    def _resize_frame_if_needed(self, frame):
        if frame is None:
            return None
        dst_w, dst_h = int(self.width), int(self.height)
        src_h, src_w = frame.shape[:2]
        if (src_w, src_h) == (dst_w, dst_h):
            return frame
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV is required to resize UmiCamera frames; install opencv-python "
                "or set width/height to 1280x1280"
            ) from exc
        if not self._resize_warned:
            self._resize_warned = True
            logger.info("%s: resizing frames %dx%d -> %dx%d", self, src_w, src_h, dst_w, dst_h)
        interpolation = cv2.INTER_AREA if dst_w <= src_w and dst_h <= src_h else cv2.INTER_LINEAR
        return cv2.resize(frame, (dst_w, dst_h), interpolation=interpolation)

    def _read_frame(self, color_mode=None):
        if self.xvlib is None:
            return None, None
        ret, img_data = self.xvlib.xv_get_color_camera_data(use_ref=True)
        if ret <= 0 or img_data is None:
            return None, None
        requested_color_mode = self.color_mode if color_mode is None else color_mode
        if requested_color_mode not in (ColorMode.RGB, ColorMode.BGR):
            raise ValueError(
                f"Invalid color mode '{requested_color_mode}'. Expected {ColorMode.RGB} or {ColorMode.BGR}."
            )
        rgb = requested_color_mode == ColorMode.RGB
        frame = img_data.frame(rgb=rgb, rotate=self.rotation)
        if frame is not None and not frame.flags.owndata:
            frame = frame.copy()
        frame = self._resize_frame_if_needed(frame)
        timestamp = getattr(img_data, "hostTimestamp", None)
        return frame, timestamp

    def _capture_loop(self) -> None:
        """Continuously decode the latest SDK frame into ``last_frame``."""
        last_timestamp = None
        # Poll at up to 100 Hz, low enough to avoid busy-waiting while still
        # keeping frame latency small for 60/100 fps cameras.
        poll_interval = min(1.0 / max(self.fps, 1), 0.01)
        error_logged = False
        while not self._stop_event.is_set():
            try:
                frame, timestamp = self._read_frame()
                if frame is not None and (timestamp is None or timestamp != last_timestamp):
                    last_timestamp = timestamp
                    with self._lock:
                        self.last_frame = frame
                    self._frame_ready.set()
                error_logged = False
            except Exception as exc:
                if not error_logged:
                    logger.warning("%s: capture loop read failed: %s", self, exc)
                    error_logged = True
            self._stop_event.wait(poll_interval)

    def read(self, color_mode=None):
        frame, _ = self._read_frame(color_mode)
        return frame

    def async_read(self, timeout_ms: float = 200):
        if not self._is_connected:
            return None
        if timeout_ms and timeout_ms > 0 and not self._frame_ready.is_set():
            self._frame_ready.wait(timeout_ms / 1000.0)
        with self._lock:
            return self.last_frame

    def disconnect(self) -> None:
        self._is_connected = False
        self._stop_event.set()
        thread = self._capture_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._capture_thread = None
        self._frame_ready.clear()
        if self.xvlib is not None:
            try:
                self.xvlib.xv_color_camera_uninit()
            except Exception as exc:
                logger.warning("%s: xv_color_camera_uninit failed: %s", self, exc)
            try:
                self.xvlib.xv_uninit()
            except Exception as exc:
                logger.warning("%s: xv_uninit failed: %s", self, exc)
            try:
                self.xvlib.instance_id = -1  # avoid double-uninit in XVLib.__del__
            except Exception:
                pass
            self.xvlib = None
        with self._lock:
            self.last_frame = None
