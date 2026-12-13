"""Scenario execution, rendering, and CLI support for the MuJoCo adapter."""

import argparse
import ctypes
import json
import math
import struct
import time
import zlib
from pathlib import Path

from adapters.mujoco_adapter import MujocoAdapter
from robot_core.config import Config
from robot_core.loop import RobotBeyin
from robot_core.memory import Hafiza
from robot_core.models import RobotState
from sensors.mujoco_sensor import MujocoRayRangeSensor
from sensors.sim_camera import SimCameraLabeler


ROOT = Path(__file__).resolve().parent.parent


class _Memory:
    """Read current and peak process working set on Windows without a dependency."""

    class _Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]

    def __init__(self):
        self.peak = 0
        self.process = None
        self.kernel32 = None
        self.psapi = None
        if hasattr(ctypes, 'windll'):
            self.kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
            self.psapi = ctypes.WinDLL('psapi', use_last_error=True)
            self.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            self.process = self.kernel32.GetCurrentProcess()
            self.psapi.GetProcessMemoryInfo.argtypes = (
                ctypes.c_void_p, ctypes.POINTER(self._Counters), ctypes.c_ulong)
            self.psapi.GetProcessMemoryInfo.restype = ctypes.c_int

    def sample(self):
        if self.process is not None:
            counters = self._Counters()
            counters.cb = ctypes.sizeof(counters)
            if self.psapi.GetProcessMemoryInfo(
                    self.process, ctypes.byref(counters), counters.cb):
                self.peak = max(self.peak, counters.WorkingSetSize)
                return counters.WorkingSetSize
        try:
            import resource
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            value = int(value * (1024 if value < 10**9 else 1))
            self.peak = max(self.peak, value)
            return value
        except ImportError:
            return 0


def _write_png(path, rgb):
    height, width, _ = rgb.shape
    raw = b''.join(b'\x00' + bytes(rgb[row].tobytes()) for row in range(height))
    def chunk(kind, payload):
        body = kind + payload
        return struct.pack('>I', len(payload)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)
    data = (b'\x89PNG\r\n\x1a\n' +
            chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))
    Path(path).write_bytes(data)


def run_mujoco_scenario(scenario, seed=0, show=False, video=None, quiet=True,
                        motion_faults=None, initial_speed=None,
                        on_control=None, on_step=None, stop_on_brake_stop=False):
    import mujoco

    scenario_file = ('scenario_s4_yuruyen_insan.json' if scenario.upper() == 'S4'
                     else f'scenario_{scenario.lower()}.json')
    scenario_path = ROOT / 'configs' / scenario_file
    with scenario_path.open('r', encoding='utf-8') as handle:
        spec = json.load(handle)
    config = Config(str(ROOT / 'configs' / 'default.json'))
    start = spec.get('robot_start', {})
    initial = RobotState(start.get('x', 0.0), start.get('y', 0.0),
                         start.get('yaw', 0.0),
                         start.get('v', 0.0) if initial_speed is None else initial_speed,
                         start.get('w', 0.0), spec.get('battery', 100.0), 0.0)
    adapter = MujocoAdapter(config, spec['world'], initial,
                            model_path=str(ROOT / 'unitree_go2' / 'scene.xml'),
                            render=show, motion_faults=motion_faults)
    try:
        for obj in spec['world']:
            if obj['class'].lower() in ('insan', 'human', 'person', 'hayvan', 'animal'):
                adapter.set_person_position(obj['x'], obj['y'])
        sensor = MujocoRayRangeSensor(adapter, seed=seed)
        camera = SimCameraLabeler.from_config(config, seed=seed)
        memory = Hafiza(':memory:', retention_days=config.get('memory.retention_days'))
        brain = RobotBeyin(config_path=str(ROOT / 'configs' / 'default.json'), memory=memory)
        static = [(obj['x'], obj['y']) for obj in spec['world']
                  if obj['class'].lower() in ('wall', 'rack', 'engel', 'obstacle')]
        brain.configure_scenario(spec.get('goals', []), static, initial,
                                 spec.get('corridor_width'))
        renderer = None
        if video:
            renderer = mujoco.Renderer(
                adapter.model,
                height=int(config.get('mujoco.render_height')),
                width=int(config.get('mujoco.render_width')))
        frames_dir = None
        if video:
            video_path = Path(video).resolve()
            frames_dir = video_path.with_name(video_path.stem + '_frames')
            frames_dir.mkdir(parents=True, exist_ok=True)
        dt = float(config.get('mujoco.control_timestep'))
        now = 0.0
        duration = float(spec.get('duration', 20.0))
        min_person_distance = math.inf
        contact_speed = None
        near_field_entry_speed = None
        body_contact_speed = None
        minimum_body_clearance = math.inf
        max_speed = 0.0
        frame_index = 0
        mem = _Memory()
        mem.sample()
        last_result = None
        braking_started = False
        while now < duration - 1e-9:
            state = adapter.state()
            world_objects = [dict(obj) for obj in spec['world']]
            for obj in world_objects:
                obj['x'] += obj.get('vx', 0.0) * now
                obj['y'] += obj.get('vy', 0.0) * now
            frame = sensor.read(now, state.x, state.y, state.yon)
            camera.observe(now, world_objects, state.x, state.y, state.yon)
            frame = camera.apply(frame, now)
            last_result = brain.step(frame, state, now=now)
            if last_result.command.v < state.v:
                braking_started = True
            if on_control is not None:
                on_control(now, state, last_result)
            adapter.send(last_result.command)
            adapter.step(dt)
            now += dt
            for obj in world_objects:
                if obj['class'].lower() in ('insan', 'human', 'person', 'hayvan', 'animal'):
                    adapter.set_person_position(obj['x'], obj['y'])
                    separation = math.hypot(obj['x'] - adapter.state().x,
                                            obj['y'] - adapter.state().y)
                    min_person_distance = min(min_person_distance, separation)
                    if separation <= config.get('safety.robot_on_ucu') + obj.get('radius', 0.30) and contact_speed is None:
                        contact_speed = adapter.state().v
                    if (separation <= config.get('safety.robot_on_ucu') + obj.get('radius', 0.30)
                            and near_field_entry_speed is None):
                        near_field_entry_speed = adapter.state().v
                    body_clearance = adapter.person_body_clearance()
                    if body_clearance is not None:
                        minimum_body_clearance = min(minimum_body_clearance, body_clearance)
                        if body_clearance <= 0.0 and body_contact_speed is None:
                            body_contact_speed = adapter.state().v
            max_speed = max(max_speed, adapter.state().v)
            if on_step is not None:
                on_step(now, adapter.state(), last_result)
            mem.sample()
            if stop_on_brake_stop and braking_started and adapter.state().v == 0.0:
                break
            if renderer is not None:
                renderer.update_scene(adapter.data)
                _write_png(frames_dir / f'{frame_index:06d}.png', renderer.render())
                frame_index += 1
            if show and last_result is not None:
                print(f' t={now:5.1f}s x={adapter.state().x:5.2f}m '
                      f'v={adapter.state().v:4.2f}m/s risk={last_result.risk.seviye}', flush=True)
            if show and adapter._viewer is not None and not adapter._viewer.is_running():
                break
            if show:
                time.sleep(dt)
        state = adapter.state()
        metrics = {'scenario': scenario, 'seed': seed, 'x': state.x,
                   'speed': state.v, 'max_speed': max_speed,
                   'min_person_distance': (None if math.isinf(min_person_distance)
                                           else min_person_distance),
                   'person_contact_speed': contact_speed,
                   'near_field_entry_speed': near_field_entry_speed,
                   'body_contact_speed': body_contact_speed,
                   'minimum_body_clearance': (
                       None if math.isinf(minimum_body_clearance)
                       else minimum_body_clearance),
                   'risk': last_result.risk.seviye if last_result else 'DUR',
                   'ram_peak_mb': round(mem.peak / (1024 * 1024), 1),
                   'ram_working_set_mb': round(mem.sample() / (1024 * 1024), 1),
                   'frames': frame_index, 'frame_directory': str(frames_dir) if frames_dir else None}
        if not quiet:
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
            if video:
                print(f'Video için PNG kareleri: {frames_dir}')
        if renderer is not None:
            renderer.close()
        memory.close()
        return metrics
    finally:
        adapter.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Go2 sliding-base 3D MuJoCo simulator')
    parser.add_argument('--senaryo', choices=('S1', 'S2'), required=True)
    parser.add_argument('--goster', action='store_true', help='Passive MuJoCo penceresini aç')
    parser.add_argument('--video', help='İstenen çıktı adı; lisanslı video paketi olmadan PNG dizisi üretir')
    args = parser.parse_args(argv)
    run_mujoco_scenario(args.senaryo, show=args.goster, video=args.video, quiet=False)

