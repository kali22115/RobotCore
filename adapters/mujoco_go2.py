"""
MuJoCo adapter for Unitree Go2 robot.
This adapter connects robot_core to MuJoCo simulation.
Requires: mujoco==4.1.0, mujoco_menagerie (unitree_go2 model)
"""

import os
import math
import time
from typing import Optional, Tuple
from dataclasses import dataclass

from robot_core.models import RobotState, Command
from robot_core.config import Config
from adapters.base import AdapterBase


@dataclass
class MujocoConfig:
    model_path: str = ''  # Path to unitree_go2 scene.xml
    timestep: float = 0.002  # MuJoCo simulation timestep
    render: bool = False  # Whether to open viewer window


class MujocoGo2Adapter(AdapterBase):
    """
    MuJoCo adapter for Unitree Go2.
    - No walking physics: body position moved via qpos, mj_forward called
    - Range data from mj_ray
    - Camera not defined in model
    """

    def __init__(self, config: MujocoConfig = None):
        self.config = config or MujocoConfig()
        self._mj_model = None
        self._mj_data = None
        self._viewer = None
        self._initialized = False
        self._last_cmd = Command(0.0, 0.0)
        self._sim_time = 0.0
        self._dt = 0.1  # Control loop dt (10 Hz)
        self._mj_dt = self.config.timestep
        self._steps_per_control = int(self._dt / self._mj_dt)
        self._lidar_angles = [i * math.pi / 180 for i in range(-180, 180)]

    def initialize(self) -> bool:
        """Initialize MuJoCo model and data."""
        try:
            import mujoco
            import mujoco.viewer

            if not self.config.model_path or not os.path.exists(self.config.model_path):
                # Try to find unitree_go2 in mujoco_menagerie
                default_paths = [
                    os.path.expanduser('~/mujoco_menagerie/unitree_go2/scene.xml'),
                    os.path.expanduser('~/mujoco_menagerie/unitree_go2/robot.xml'),
                    './unitree_go2/scene.xml',
                    './unitree_go2/robot.xml',
                ]
                for p in default_paths:
                    if os.path.exists(p):
                        self.config.model_path = p
                        break

            if not self.config.model_path or not os.path.exists(self.config.model_path):
                print(f'MuJoCo model not found. Tried: {default_paths}')
                print('Please install mujoco_menagerie and set model_path')
                return False

            self._mj_model = mujoco.MjModel.from_xml_path(self.config.model_path)
            self._mj_data = mujoco.MjData(self._mj_model)

            # Find robot body id (usually 'trunk' or 'base' for Go2)
            self._body_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, 'trunk')
            if self._body_id < 0:
                self._body_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, 'base')
            if self._body_id < 0:
                self._body_id = 1  # Default to first body after world

            # Resolve the free root joint instead of assuming qpos begins at index 0.
            self._root_qpos_adr = None
            self._root_dof_adr = None
            for joint_id in range(self._mj_model.njnt):
                if (self._mj_model.jnt_bodyid[joint_id] == self._body_id and
                        self._mj_model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE):
                    self._root_qpos_adr = int(self._mj_model.jnt_qposadr[joint_id])
                    self._root_dof_adr = int(self._mj_model.jnt_dofadr[joint_id])
                    break
            if self._root_qpos_adr is None:
                raise ValueError('Go2 gövdesinde serbest kök eklemi bulunamadı')

            # Find joint addresses for velocity control (if available)
            self._dof_adr = []
            for i in range(self._mj_model.njnt):
                if self._mj_model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE:
                    name = mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
                    if name and any(x in name for x in ['hip', 'thigh', 'calf', 'wheel']):
                        self._dof_adr.append(i)

            if self.config.render:
                self._viewer = mujoco.viewer.launch_passive(self._mj_model, self._mj_data)

            self._initialized = True
            print(f'MuJoCo Go2 adapter initialized: {self.config.model_path}')
            print(f'  Body ID: {self._body_id}, DOFs: {len(self._dof_adr)}')
            return True

        except Exception as e:
            print(f'MuJoCo initialization failed: {e}')
            import traceback
            traceback.print_exc()
            return False

    def state(self) -> RobotState:
        """Get current robot state from MuJoCo."""
        if not self._initialized:
            return RobotState(0, 0, 0, 0, 0, 100.0, self._sim_time)

        import mujoco

        # Get body position and orientation
        pos = self._mj_data.xpos[self._body_id]
        quat = self._mj_data.xquat[self._body_id]

        # Convert quaternion to yaw
        yaw = self._quat_to_yaw(quat)

        # Get linear velocity in world frame
        vel = self._mj_data.cvel[self._body_id][3:6]
        v = math.hypot(vel[0], vel[1])

        # Get angular velocity (yaw rate)
        w = self._mj_data.cvel[self._body_id][2]

        return RobotState(
            x=pos[0],
            y=pos[1],
            yon=yaw,
            v=v,
            w=w,
            batarya_yuzde=100.0,  # Simulated
            zaman=self._sim_time
        )

    def send(self, cmd: Command):
        """Send velocity command to MuJoCo simulation."""
        self._last_cmd = cmd

    def emergency_stop(self):
        """Stop the kinematic simulation without reusing the command path."""
        self._last_cmd = Command(0.0, 0.0)

    def step(self, dt: float = None):
        """Step simulation by control dt (default 0.1s)."""
        if not self._initialized:
            return

        if dt is None:
            dt = self._dt
        if dt <= 0 or not math.isfinite(dt):
            raise ValueError('dt pozitif ve sonlu olmalı')
        self._dt = dt

        import mujoco

        # Apply velocity command to robot body (simple kinematic control)
        # For Go2, we'd normally use joint position control, but here we move base directly
        self._apply_velocity_command()

        # This adapter is kinematic: the free body is placed through qpos.
        mujoco.mj_forward(self._mj_model, self._mj_data)
        self._sim_time += dt

        # Update viewer
        if self._viewer:
            self._viewer.sync()

    def _apply_velocity_command(self):
        """Apply velocity command by modifying qvel/qpos."""
        import mujoco

        v = self._last_cmd.v
        w = self._last_cmd.w

        # Get current orientation
        quat = self._mj_data.xquat[self._body_id]
        yaw = self._quat_to_yaw(quat)

        # New orientation
        new_yaw = yaw + w * self._dt

        # New position
        dx = v * self._dt * math.cos(yaw)
        dy = v * self._dt * math.sin(yaw)

        # Update qpos (position + orientation)
        # qpos[0:3] = position, qpos[3:7] = quaternion
        qpos = self._root_qpos_adr
        qvel = self._root_dof_adr
        self._mj_data.qpos[qpos] += dx
        self._mj_data.qpos[qpos + 1] += dy
        self._mj_data.qpos[qpos + 3:qpos + 7] = self._yaw_to_quat(new_yaw)

        # Update qvel
        self._mj_data.qvel[qvel] = v * math.cos(yaw)
        self._mj_data.qvel[qvel + 1] = v * math.sin(yaw)
        self._mj_data.qvel[qvel + 2] = 0.0
        self._mj_data.qvel[qvel + 3] = 0.0
        self._mj_data.qvel[qvel + 4] = 0.0
        self._mj_data.qvel[qvel + 5] = w

    def _quat_to_yaw(self, quat) -> float:
        """Convert quaternion to yaw angle."""
        # quat: [w, x, y, z]
        w, x, y, z = quat[0], quat[1], quat[2], quat[3]
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _yaw_to_quat(self, yaw) -> list:
        """Convert yaw to quaternion [w, x, y, z]."""
        return [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    def get_lidar_scan(self, max_range: float = 10.0) -> list:
        """Get 360-degree LiDAR scan using mj_ray."""
        if not self._initialized:
            return [(max_range, 0)] * len(self._lidar_angles)

        import mujoco

        # Get robot position and orientation
        pos = self._mj_data.xpos[self._body_id]
        quat = self._mj_data.xquat[self._body_id]
        yaw = self._quat_to_yaw(quat)

        scan = []
        for angle in self._lidar_angles:
            # mj_ray expects a normalized direction vector, not an endpoint.
            ray_angle = yaw + angle
            dx = math.cos(ray_angle)
            dy = math.sin(ray_angle)
            dz = 0.0  # Horizontal scan

            # Cast ray
            geom_id = -1
            dist = max_range
            ray_from = [pos[0], pos[1], pos[2]]
            ray_direction = [dx, dy, dz]

            try:
                geom_id = [-1]
                result = mujoco.mj_ray(self._mj_model, self._mj_data, ray_from,
                                      ray_direction, None, 1, self._body_id, geom_id)
                if result >= 0:
                    dist = min(float(result), max_range)
            except (TypeError, ValueError, RuntimeError):
                dist = max_range

            scan.append((dist, angle))

        return scan

    def close(self):
        """Clean up resources."""
        if self._viewer:
            self._viewer.close()
        self._viewer = None
        self._initialized = False


def find_unitree_go2_model() -> Optional[str]:
    """Try to find Unitree Go2 model in common locations."""
    search_paths = [
        os.path.expanduser('~/mujoco_menagerie/unitree_go2/scene.xml'),
        os.path.expanduser('~/mujoco_menagerie/unitree_go2/robot.xml'),
        os.path.expanduser('~/mujoco/unitree_go2/scene.xml'),
        './unitree_go2/scene.xml',
        './mujoco_menagerie/unitree_go2/scene.xml',
    ]

    for path in search_paths:
        if os.path.exists(path):
            return path

    return None


def run_mujoco_demo():
    """Demo function to test MuJoCo adapter."""
    model_path = find_unitree_go2_model()
    if not model_path:
        print('Unitree Go2 model not found.')
        print('Please clone mujoco_menagerie: git clone https://github.com/google-deepmind/mujoco_menagerie')
        print('Or download unitree_go2 from the repository.')
        return

    config = MujocoConfig(model_path=model_path, render=True)
    adapter = MujocoGo2Adapter(config)

    if not adapter.initialize():
        return

    print('MuJoCo Go2 demo started. Press Ctrl+C to exit.')

    try:
        # Simple test: move forward, turn, move
        for i in range(100):
            if i < 30:
                adapter.send(Command(v=0.5, w=0.0))
            elif i < 40:
                adapter.send(Command(v=0.0, w=1.0))
            else:
                adapter.send(Command(v=0.5, w=0.0))

            adapter.step()
            state = adapter.state()
            scan = adapter.get_lidar_scan()

            if i % 10 == 0:
                min_dist = min(d for d, _ in scan if d > 0)
                print(f't={state.zaman:.1f} pos=({state.x:.2f},{state.y:.2f}) yaw={state.yon:.2f} v={state.v:.2f} min_range={min_dist:.2f}')

            time.sleep(0.01)

    except KeyboardInterrupt:
        print('\nInterrupted')
    finally:
        adapter.close()


if __name__ == '__main__':
    run_mujoco_demo()
