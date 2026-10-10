"""E28 T7/T8 RAM gate (coordinator rule 2026-10-10): before each new cell wait until free physical RAM >= 1.5 GB,
polling every 60 s.  Free RAM read with Win32 GlobalMemoryStatusEx (ullAvailPhys), the same quantity as
(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory."""
import ctypes, time


class _MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_gb():
    m = _MS(); m.dwLength = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2 ** 30


import os
_GATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "T8", "ramgate_gb.txt")


def threshold(default):
    """Coordinator override, re-read at every poll: results/T8/ramgate_gb.txt (2026-10-10 03:3x: 0.4 GB, main thread)."""
    try:
        return float(open(_GATE_FILE).read().strip())
    except Exception:
        return default


def wait(min_gb=1.5, poll=60):
    waited = 0
    while free_gb() < threshold(min_gb):
        time.sleep(poll); waited += poll
    return waited
