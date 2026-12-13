import math

from adapters.motion_faults import MotionFaultModel
from robot_core.models import Command, RobotState


class HeadlessAdapter:
    """Small deterministic unicycle model used by headless and 2D sims."""

    def __init__(self, initial_state=None, dt: float = 0.1, max_accel: float = 1.0,
                 motion_faults=None):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('dt pozitif ve sonlu olmalı')
        if not math.isfinite(max_accel) or max_accel <= 0:
            raise ValueError('max_accel pozitif ve sonlu olmalı')
        self.dt = dt
        self.max_accel = max_accel
        self.motion = MotionFaultModel(motion_faults)
        self._state = initial_state or RobotState(0, 0, 0, 0, 0, 100, 0)
        self._emergency_stop_latched = False

    def send(self, cmd: Command):
        if self._emergency_stop_latched:
            cmd = Command(0.0, 0.0)
        if not all(math.isfinite(value) for value in (cmd.v, cmd.w)):
            self.motion.reset()
            cmd = Command(0.0, 0.0)
            next_v = 0.0
        else:
            active = self.motion.command_for_tick(cmd, self.dt)
            target_v = self.motion.target_speed(active.v)
            acceleration = self.motion.acceleration_limit(
                self._state.v, target_v, self.max_accel)
            delta_v = max(-acceleration * self.dt,
                          min(acceleration * self.dt, target_v - self._state.v))
            next_v = self._state.v + delta_v
            cmd = active
        dt = self.dt
        yaw_mid = self._state.yon + cmd.w * dt / 2.0
        yaw = math.atan2(math.sin(self._state.yon + cmd.w * dt),
                         math.cos(self._state.yon + cmd.w * dt))
        self._state = RobotState(
            x=self._state.x + next_v * math.cos(yaw_mid) * dt,
            y=self._state.y + next_v * math.sin(yaw_mid) * dt,
            yon=yaw,
            v=next_v,
            w=cmd.w,
            batarya_yuzde=self._state.batarya_yuzde,
            zaman=self._state.zaman + dt,
        )

    def emergency_stop(self):
        self._emergency_stop_latched = True
        self.motion.reset()
        self._state = RobotState(
            self._state.x, self._state.y, self._state.yon,
            0.0, 0.0, self._state.batarya_yuzde, self._state.zaman)

    def state(self) -> RobotState:
        return self._state
