# 触发 lerobot 内置相机配置注册（CameraConfig ChoiceRegistry），供 YAML 解析使用
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
