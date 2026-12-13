from abc import ABC, abstractmethod
from robot_core.models import Command, RobotState

class AdapterBase(ABC):
    @abstractmethod
    def send(self, cmd: Command): pass
    @abstractmethod
    def state(self) -> RobotState: pass

    @abstractmethod
    def emergency_stop(self): pass
