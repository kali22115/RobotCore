"""Deterministic optional command and braking faults for simulation adapters."""

import math
from collections import deque

from robot_core.models import Command


class MotionFaultModel:
    def __init__(self, settings=None):
        settings = settings or {}
        delay = settings.get('actuator_delay', {})
        tracking = settings.get('speed_tracking', {})
        braking = settings.get('braking_accel', {})
        self.delay_enabled = bool(delay.get('enabled', False))
        self.delay_seconds = float(delay.get('seconds', 0.0)) if self.delay_enabled else 0.0
        self.tracking_enabled = bool(tracking.get('enabled', False))
        self.tracking_factor = float(tracking.get('factor', 1.0)) if self.tracking_enabled else 1.0
        self.braking_enabled = bool(braking.get('enabled', False))
        self.braking_factor = float(braking.get('factor', 1.0)) if self.braking_enabled else 1.0
        self._pending = deque()
        self._active = Command(0.0, 0.0)

    def command_for_tick(self, command: Command, dt: float) -> Command:
        if not self.delay_enabled or self.delay_seconds == 0.0:
            self._active = command
            return command
        delay_ticks = max(1, math.ceil(self.delay_seconds / dt - 1e-12))
        self._pending.append(command)
        if len(self._pending) > delay_ticks:
            self._active = self._pending.popleft()
        return self._active

    def target_speed(self, command_speed: float) -> float:
        if self.tracking_enabled:
            return command_speed * self.tracking_factor
        return command_speed

    def acceleration_limit(self, current_speed: float, target_speed: float, nominal: float) -> float:
        if self.braking_enabled and target_speed < current_speed:
            return nominal * self.braking_factor
        return nominal

    def reset(self) -> None:
        self._pending.clear()
        self._active = Command(0.0, 0.0)
