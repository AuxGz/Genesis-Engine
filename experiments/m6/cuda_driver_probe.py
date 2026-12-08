"""Probe CUDA driver exports and initialization using nvcuda.dll only (no toolkit)."""
import ctypes
import os
import sys

if os.name != "nt":
    raise SystemExit("This probe requires Windows")

driver = ctypes.WinDLL("nvcuda.dll")
symbols = (
    "cuInit", "cuDriverGetVersion", "cuDeviceGetCount", "cuDeviceGet",
    "cuDeviceGetUuid_v2", "cuDeviceGetUuid", "cuImportExternalMemory",
    "cuExternalMemoryGetMappedBuffer", "cuDestroyExternalMemory",
    "cuImportExternalSemaphore", "cuSignalExternalSemaphoresAsync",
    "cuWaitExternalSemaphoresAsync", "cuDestroyExternalSemaphore",
)
print("CUDA_DRIVER module=nvcuda.dll")
for name in symbols:
    print(f" CUDA_SYMBOL {name}={'available' if hasattr(driver, name) else 'missing'}")

# Driver API calls establish that exports resolve and driver initialization works.
init = driver.cuInit
init.argtypes = [ctypes.c_uint]
init.restype = ctypes.c_int
version = driver.cuDriverGetVersion
version.argtypes = [ctypes.POINTER(ctypes.c_int)]
version.restype = ctypes.c_int
rc_init = init(0)
driver_version = ctypes.c_int()
rc_version = version(ctypes.byref(driver_version))
print(f" CUDA_CALL cuInit={rc_init} cuDriverGetVersion_rc={rc_version} version={driver_version.value}")
if rc_init != 0 or rc_version != 0:
    sys.exit(2)
