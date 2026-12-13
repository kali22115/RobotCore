"""MuJoCo-backed sliding-base adapter for the Unitree Go2 visual model."""

import math
from functools import lru_cache

from adapters.base import AdapterBase
from adapters.motion_faults import MotionFaultModel
from robot_core.models import Command, RobotState


@lru_cache(maxsize=8)
def _compiled_scene(xml_path, static_geoms, has_person, person_radius, person_half_length):
    import mujoco

    spec = mujoco.MjSpec.from_file(xml_path)
    for name, x, y, radius in static_geoms:
        spec.worldbody.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[x, y, radius], size=[radius, 0, 0],
            rgba=[0.90, 0.22, 0.12, 1.0], contype=0, conaffinity=0)
    if has_person:
        body = spec.worldbody.add_body(name='scenario_person', pos=[0, 0, 0.65])
        body.add_freejoint(name='scenario_person_free')
        body.add_geom(
            name='scenario_person_capsule',
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[person_radius, person_half_length, 0],
            rgba=[0.15, 0.38, 0.88, 1.0], contype=0, conaffinity=0)
    model = spec.compile()
    base_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'base')
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        while body_id > 0:
            if body_id == base_body:
                model.geom_group[geom_id] = 1
                break
            body_id = int(model.body_parentid[body_id])
    return model


class MujocoAdapter(AdapterBase):
    """Moves the Go2 body as a bounded-acceleration kinematic base."""

    def __init__(self, config, objects=(), initial_state=None, model_path='unitree_go2/scene.xml',
                 render=False, motion_faults=None):
        import mujoco

        self.mujoco = mujoco
        self.config = config
        self.motion = MotionFaultModel(
            motion_faults if motion_faults is not None
            else config.data.get('motion_faults', {}))
        self.dt = float(config.get('mujoco.control_timestep'))
        self.max_accel = float(config.get('robot.max_accel'))
        self.max_w = float(config.get('robot.max_w'))
        self._objects = list(objects)
        static_geoms = tuple(
            (f'scenario_obstacle_{i}', float(obj['x']), float(obj['y']),
             float(obj.get('radius', config.get('sensor.default_radius'))))
            for i, obj in enumerate(self._objects)
            if str(obj.get('class', '')).lower() not in
            ('insan', 'human', 'person', 'hayvan', 'animal', 'cat', 'dog'))
        has_person = any(str(obj.get('class', '')).lower() in
                         ('insan', 'human', 'person', 'hayvan', 'animal', 'cat', 'dog')
                         for obj in self._objects)
        self.model = _compiled_scene(
            str(model_path), static_geoms, has_person,
            float(config.get('mujoco.person_capsule_radius')),
            float(config.get('mujoco.person_capsule_half_length')))
        self.data = mujoco.MjData(self.model)
        self.base_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, 'base')
        self.robot_collision_geoms = []
        for geom_id, body_id in enumerate(self.model.geom_bodyid):
            if int(self.model.geom_contype[geom_id]) == 0:
                continue
            ancestor = int(body_id)
            while ancestor > 0:
                if ancestor == self.base_body:
                    self.robot_collision_geoms.append(geom_id)
                    break
                ancestor = int(self.model.body_parentid[ancestor])
        self.person_collision_geom = (
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM,
                'scenario_person_capsule')
            if has_person else -1)
        self.base_joint = next(
            i for i, body_id in enumerate(self.model.jnt_bodyid)
            if int(body_id) == self.base_body and
            int(self.model.jnt_type[i]) == int(mujoco.mjtJoint.mjJNT_FREE))
        self.base_qpos = int(self.model.jnt_qposadr[self.base_joint])
        self.base_dof = int(self.model.jnt_dofadr[self.base_joint])
        self.person_qpos = None
        if has_person:
            joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, 'scenario_person_free')
            self.person_qpos = int(self.model.jnt_qposadr[joint_id])
        initial_state = initial_state or RobotState(0, 0, 0, 0, 0, 100, 0)
        q = self.base_qpos
        self.data.qpos[q:q + 3] = (initial_state.x, initial_state.y, 0.445)
        self._yaw = float(initial_state.yon)
        self.data.qpos[q + 3:q + 7] = self._quat(self._yaw)
        self._v = float(initial_state.v)
        self._w = float(initial_state.w)
        self._battery = float(initial_state.batarya_yuzde)
        self._time = float(initial_state.zaman)
        self._target = Command(0.0, 0.0)
        self._emergency_stop_latched = False
        self._viewer = None
        mujoco.mj_forward(self.model, self.data)
        if render:
            import mujoco.viewer
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)

    @staticmethod
    def _quat(yaw):
        return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))

    def send(self, cmd: Command):
        if self._emergency_stop_latched:
            self._target = Command(0.0, 0.0)
            return
        if not all(math.isfinite(value) for value in (cmd.v, cmd.w)):
            self.motion.reset()
            self._target = Command(0.0, 0.0)
        else:
            requested = Command(
                max(0.0, min(float(cmd.v), self.config.get('robot.max_v'))),
                max(-self.max_w, min(float(cmd.w), self.max_w)))
            self._target = self.motion.command_for_tick(requested, self.dt)

    def emergency_stop(self):
        self._emergency_stop_latched = True
        self.motion.reset()
        self._v = 0.0
        self._w = 0.0
        self._target = Command(0.0, 0.0)
        self.data.qvel[self.base_dof:self.base_dof + 6] = 0.0
        self.mujoco.mj_forward(self.model, self.data)

    def step(self, dt=None):
        dt = self.dt if dt is None else float(dt)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('dt pozitif ve sonlu olmalı')
        target_v = self.motion.target_speed(self._target.v)
        acceleration = self.motion.acceleration_limit(self._v, target_v, self.max_accel)
        delta = max(-acceleration * dt,
                    min(acceleration * dt, target_v - self._v))
        self._v += delta
        self._w = self._target.w
        yaw_mid = self._yaw + self._w * dt / 2.0
        q = self.base_qpos
        self.data.qpos[q] += self._v * math.cos(yaw_mid) * dt
        self.data.qpos[q + 1] += self._v * math.sin(yaw_mid) * dt
        self._yaw = math.atan2(math.sin(self._yaw + self._w * dt),
                               math.cos(self._yaw + self._w * dt))
        self.data.qpos[q + 3:q + 7] = self._quat(self._yaw)
        self.data.qvel[self.base_dof:self.base_dof + 6] = (
            self._v * math.cos(self._yaw), self._v * math.sin(self._yaw),
            0.0, 0.0, 0.0, self._w)
        self._time += dt
        self.mujoco.mj_forward(self.model, self.data)
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    def set_person_position(self, x, y, z=0.65):
        if self.person_qpos is None:
            return
        q = self.person_qpos
        self.data.qpos[q:q + 3] = (x, y, z)
        self.mujoco.mj_forward(self.model, self.data)

    def person_body_clearance(self):
        """Signed minimum distance from the Go2 collision geoms to the person."""
        if self.person_collision_geom < 0:
            return None
        distances = (
            self.mujoco.mj_geomDistance(
                self.model, self.data, geom_id,
                self.person_collision_geom, self.config.get('sensor.max_range'),
                None)
            for geom_id in self.robot_collision_geoms
        )
        return min(distances)

    def state(self) -> RobotState:
        q = self.base_qpos
        return RobotState(float(self.data.qpos[q]), float(self.data.qpos[q + 1]),
                          self._yaw, self._v, self._w, self._battery, self._time)

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
