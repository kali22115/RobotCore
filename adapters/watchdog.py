"""Independent command-age watchdog for adapter command delivery."""

import math
import threading
import time


class CommandWatchdog:
    def __init__(self, adapter, timeout_seconds, poll_seconds,
                 clock=time.monotonic, start_monitor=True):
        if (not math.isfinite(timeout_seconds) or timeout_seconds <= 0 or
                not math.isfinite(poll_seconds) or poll_seconds <= 0):
            raise ValueError('Watchdog zamanları pozitif ve sonlu olmalı')
        self.adapter = adapter
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds
        self.clock = clock
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._last_success = clock()
        self._tripped = False
        self._monitor = None
        self._monitor_enabled = start_monitor
        if start_monitor:
            self._monitor = threading.Thread(
                target=self._monitor_loop,
                name='adapter-command-watchdog',
                daemon=True)
            self._monitor.start()

    @property
    def tripped(self):
        with self._lock:
            return self._tripped

    def _trip(self):
        with self._lock:
            if self._tripped:
                return
            self._tripped = True
        self.adapter.emergency_stop()

    def check(self):
        with self._lock:
            expired = (not self._tripped and
                       self.clock() - self._last_success >= self.timeout_seconds)
        if expired:
            self._trip()
        return self.tripped

    def _monitor_loop(self):
        while not self._stop_event.wait(self.poll_seconds):
            self.check()
            if self.tripped:
                return

    def send(self, command):
        if self.check():
            raise RuntimeError('Komut watchdog süresi doldu; acil duruş etkin')
        try:
            self.adapter.send(command)
        except Exception:
            self._trip()
            raise
        with self._lock:
            if self._tripped:
                raise RuntimeError('Komut watchdog gönderim sırasında duruşa geçti')
            self._last_success = self.clock()

    def emergency_stop(self):
        self._trip()

    def state(self):
        return self.adapter.state()

    def close(self):
        self._stop_event.set()
        if self._monitor is not None:
            self._monitor.join()
            self._monitor = None
