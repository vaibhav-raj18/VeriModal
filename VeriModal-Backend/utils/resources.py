"""Small, dependency-free resource probes (memory) for CPU-only machines.

``psutil`` is used when installed but is not required. Every function returns
``None`` instead of raising when the platform gives no answer, so callers can
always fall back to a conservative default. The Windows branches use only the
standard library (``ctypes``); they could not be run on the Linux build
machine and are marked as such in docs/TESTING.md.
"""

import os
import sys


def peak_rss_mb():
    """Peak resident memory of this process in MB, or ``None`` if unknown."""
    try:
        if sys.platform.startswith("win"):
            return _windows_peak_working_set_mb()
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kilobytes, macOS bytes.
        return round(peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024, 1)
    except Exception:  # noqa: BLE001 - diagnostics must never break a job
        return None


def available_ram_mb():
    """Memory that can be used without swapping, in MB, or ``None`` if unknown."""
    try:
        import psutil

        return round(psutil.virtual_memory().available / (1024 * 1024), 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        if sys.platform.startswith("win"):
            return _windows_available_mb()
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1024, 1)
        pages = os.sysconf("SC_AVPHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return round(pages * size / (1024 * 1024), 1)
    except Exception:  # noqa: BLE001
        return None


def choose_batch_size(configured, available_mb):
    """Classifier batch size. ``configured`` > 0 is an explicit user choice.

    With 0 ("auto") the size follows free memory: Xception activations grow
    with the batch, and the project must stay usable on 8 GB machines that
    also run a browser. The thresholds are conservative engineering defaults,
    not measurements; override with VERIMODAL_BATCH_SIZE.
    """
    if configured and configured > 0:
        return int(configured)
    if available_mb is None:
        return 4
    if available_mb < 2500:
        return 1
    if available_mb < 4000:
        return 2
    if available_mb < 7000:
        return 4
    return 8


# ---------------------------------------------------------------- windows --
def _windows_peak_working_set_mb():
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return None
    return round(counters.PeakWorkingSetSize / (1024 * 1024), 1)


def _windows_available_mb():
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return round(status.ullAvailPhys / (1024 * 1024), 1)
