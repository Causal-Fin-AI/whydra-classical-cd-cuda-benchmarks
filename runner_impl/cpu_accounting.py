"""Count user and kernel CPU seconds once per observed benchmark process."""

import os
import psutil


class TreeCPU:
    def __init__(self):
        self.observed = {}
        self.handles = {}
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            self.api = ctypes.WinDLL('kernel32', use_last_error=True)
            self.api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            self.api.OpenProcess.restype = wintypes.HANDLE
            self.api.CloseHandle.argtypes = [wintypes.HANDLE]
            self.api.CloseHandle.restype = wintypes.BOOL
            pointer = ctypes.POINTER(wintypes.FILETIME)
            self.api.GetProcessTimes.argtypes = [wintypes.HANDLE, pointer, pointer, pointer, pointer]
            self.api.GetProcessTimes.restype = wintypes.BOOL

    def observe(self, proc):
        try:
            created = proc.create_time()
            times = proc.cpu_times()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return None, None, None
        key = proc.pid, created
        self.observed[key] = times.user + times.system
        if os.name == 'nt' and key not in self.handles:
            self.handles[key] = self.api.OpenProcess(0x1000, False, proc.pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        return created, times.user, times.system

    def _windows_times(self, handle):
        import ctypes
        from ctypes.wintypes import FILETIME
        times = [FILETIME() for _ in range(4)]
        if not handle or not self.api.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return None
        created, exited, kernel, user = [(t.dwHighDateTime << 32) + t.dwLowDateTime for t in times]
        return created / 10_000_000 - 11644473600, (kernel + user) / 10_000_000, bool(exited)

    def finish(self, process, wall_seconds):
        sampled = sum(self.observed.values()) if self.observed else None
        totals = dict(self.observed)
        os_final = 0
        if os.name == 'nt':
            # Popen retains its original process handle after wait(). This covers
            # even a worker that exited before the first psutil sampling cycle.
            parent = self._windows_times(int(process._handle))
            if parent:
                created, seconds, exited = parent
                key = next((k for k in totals if k[0] == process.pid and abs(k[1] - created) < .01),
                           (process.pid, created))
                totals[key] = seconds
                os_final += int(exited)
            for key, handle in self.handles.items():
                if key[0] == process.pid and parent:
                    continue
                terminal = self._windows_times(handle)
                if terminal and abs(terminal[0] - key[1]) < .01:
                    totals[key] = max(totals[key], terminal[1])
                    os_final += int(terminal[2])
        cpu_seconds = sum(totals.values()) if totals else None
        return {'sampled_cpu_seconds': sampled, 'cpu_seconds': cpu_seconds,
                'cpu_utilization_percent_of_one_core': (100 * cpu_seconds / wall_seconds
                                                       if cpu_seconds is not None and wall_seconds > 0 else None),
                'observed_process_count': len(totals), 'os_final_cpu_process_count': os_final,
                'cpu_scope': 'User + kernel seconds for observed worker processes over their whole lifetime. '
                             'Windows queries retained process handles after worker exit. Short-lived children '
                             'that end between tree samples can be missed.'}

    def close(self):
        if os.name == 'nt':
            for handle in self.handles.values():
                if handle:
                    self.api.CloseHandle(handle)
            self.handles.clear()
