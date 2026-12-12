"""Peak resident memory of the current process, in bytes."""

import sys


def peak_resident_bytes():
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes as win

        class ProcessMemoryCounters(ct.Structure):
            _fields_ = [
                ("size", win.DWORD), ("page_fault_count", win.DWORD),
                ("peak_working_set", ct.c_size_t), ("working_set", ct.c_size_t),
                ("peak_paged_pool", ct.c_size_t), ("paged_pool", ct.c_size_t),
                ("peak_nonpaged_pool", ct.c_size_t), ("nonpaged_pool", ct.c_size_t),
                ("pagefile", ct.c_size_t), ("peak_pagefile", ct.c_size_t),
            ]

        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = win.HANDLE
        query = kernel.K32GetProcessMemoryInfo
        query.argtypes = [win.HANDLE, ct.POINTER(ProcessMemoryCounters), win.DWORD]
        query.restype = win.BOOL
        counters = ProcessMemoryCounters()
        counters.size = ct.sizeof(counters)
        if not query(kernel.GetCurrentProcess(), ct.byref(counters), counters.size):
            raise ct.WinError(ct.get_last_error())
        return counters.peak_working_set
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    return None
