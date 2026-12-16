# register plugin
import lerobot_robot_ufactory.cameras.umi_camera
import lerobot_robot_ufactory.robots.uf_robot
import lerobot_robot_ufactory.robots.uf_mock_robot
import lerobot_robot_ufactory.teleoperators.uf_mock_teleop
import lerobot_robot_ufactory.teleoperators.gello_teleop
import lerobot_robot_ufactory.teleoperators.pika_teleop
import lerobot_robot_ufactory.teleoperators.space_mouse
import lerobot_robot_ufactory.teleoperators.umi_teleop

# 优化 streaming video encoding：编码线程用 av.VideoFrame.from_ndarray 替换 PIL 路径
# 可通过 UF_DISABLE_STREAMING_VIDEO_PATCH=1 关闭
from lerobot_robot_ufactory.utils.video_encoder_patch import apply_streaming_video_patch as _apply_streaming_video_patch
# 用 uFactory 实现替换 lerobot 的工厂函数，可通过 UF_LEROBOT_PATCH_TYPE=1 开启
from lerobot_robot_ufactory.utils.lerobot_module_patch import (
    apply_lerobot_module_patch_if_enabled as _apply_lerobot_module_patch_if_enabled,
    patch_lerobot_modules,
)

_apply_streaming_video_patch()
_apply_lerobot_module_patch_if_enabled()
