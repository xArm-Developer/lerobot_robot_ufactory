import numpy as np
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.robots import Robot
from lerobot_robot_ufactory.context import get_active_teleop
from .uf_mock_robot_config import UFMockRobotConfig


CARTESIAN_OBS_KEYS = [
    "pose.x", "pose.y", "pose.z", "pose.rx", "pose.ry", "pose.rz",
    # un-comment if you need more features below:
    # "velo.x", "velo.y", "velo.z", "velo.rx", "velo.ry", "velo.rz",
]

CARTESIAN_ACTION_KEYS = [
    "pose.x", "pose.y", "pose.z", "pose.rx", "pose.ry", "pose.rz",
]


class UFMockRobot(Robot):

    config_class = UFMockRobotConfig
    name = "UFACTORY Mock Robot"

    def __init__(self, config: UFMockRobotConfig, prefix=''):
        super().__init__(config)
        self.prefix = '' if not prefix else f"{prefix}."
        self.config = config
        self._dof = config.robot_dof
        self._control_space = self.config.control_space
        if self._control_space == "joint" and (self._dof == None or (not self._dof in (5, 6, 7))):
            raise ValueError(f"Please specify the correct DOF uf_robot!, got {self._dof}")
        self._jnt_obs_has_vel = config.observe_joint_vel if self._control_space == "joint" else False
        self._is_connected = False
        self._is_calibrated =True
        self._teleop_actions = []

        self.cameras = make_cameras_from_configs(config.cameras)

        self._gripper_type = self.config.gripper_type

    @property
    def _robot_state_features(self)-> dict:
        if self._control_space == "joint":
            state_features = {f"{self.prefix}J{motor}.pos": float for motor in range(1, self._dof+1)}
            if self._jnt_obs_has_vel:
                state_features.update({f"{self.prefix}J{motor}.vel": float for motor in range(1, self._dof+1)})
            if self._gripper_type > 0:
                state_features.update({f"{self.prefix}gripper.pos": float})
        elif self._control_space == "cartesian":
            state_features = {f"{self.prefix}{key}": float for key in CARTESIAN_OBS_KEYS}
            if self._gripper_type > 0:
                state_features.update({f"{self.prefix}gripper.pos": float})
        else:
            raise ValueError(f"Please check the given control space of uf_robot! got {self._control_space}")
        return state_features
    
    @property
    # CHECK!! channel first or last?
    def _cam_features(self) -> dict:
        cam_ft = {}
        for cam_key, cam in self.cameras.items():
            cam_ft[f"{self.prefix}{cam_key}"] = (cam.height, cam.width, 3)
        return cam_ft

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._robot_state_features, **self._cam_features}

    @property
    def action_features(self)-> dict:
        if self._control_space == "joint":
            action_ft = {f"{self.prefix}J{motor}.pos": float for motor in range(1, self._dof+1)}
        elif self._control_space == "cartesian":
            action_ft = {f"{self.prefix}{key}": float for key in CARTESIAN_ACTION_KEYS}
        else:
            raise ValueError(f"Please check the given control space of uf_robot! got {self._control_space}")
        # Consider adding velocity configuration ??
        if self._gripper_type > 0:
            action_ft.update({f"{self.prefix}gripper.pos": float})
        return action_ft
    
    def connect(self, calibrate: bool = True) -> None:
        self._is_connected = True
        for cam in self.cameras.values():
            cam.connect()
            self._is_connected = self._is_connected and cam.is_connected

        self.configure()
        if calibrate:  
            self.calibrate()

    def configure(self) -> None:
        # Mock robot has no physical arm to reset; reset the linked teleop's
        # reference/base pose so each episode starts from config.robot_base_pose
        # instead of the previous episode's last action pose.
        teleop = get_active_teleop(self.config.teleop_id)
        if teleop is not None and hasattr(teleop, "reset_initial_pose"):
            teleop.reset_initial_pose()

    def calibrate(self) -> None:
        self._is_calibrated = True
        pass # CHECK! currently No-op

    def get_observation(self) -> dict[str, np.ndarray]:
        teleop = get_active_teleop(self.config.teleop_id)
        new_act = teleop.get_action() if teleop else {}
        # Capture images from cameras
        for cam_key, cam in self.cameras.items():
            frame = cam.async_read()
            if frame is None:
                raise ConnectionError(f"Camera '{cam_key}' returned no frame")
            new_act[f"{self.prefix}{cam_key}"] = frame

        return new_act

    def send_action(self, action: dict) -> np.ndarray:
        return action

    def disconnect(self) -> None:
        for cam in self.cameras.values():
            cam.disconnect()

        self._is_connected = False
    
    @property
    def is_calibrated(self) -> bool:
        """Whether the robot is currently calibrated or not. Should be always `True` if not applicable"""
        return self._is_calibrated

    @property
    def is_connected(self) -> bool:
        """Whether the robot is currently calibrated or not. Should be always `True` if not applicable"""
        return self._is_connected



