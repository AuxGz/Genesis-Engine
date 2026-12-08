use ash::vk;
use cudarc::driver::sys;
use std::mem::{offset_of, size_of};

// CUDA Driver API CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC (cudarc bindgen, #[repr(C)]).
// On Windows x64: type@0, union@8 (Win32 { HANDLE, name }), flags@24, reserved@28; size 96.
const _: () = assert!(size_of::<sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC>() == 96);
const _: () = assert!(offset_of!(sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC, handle) == 8);
const _: () = assert!(offset_of!(sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC, flags) == 24);

pub unsafe fn import_and_roundtrip(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    handle: vk::HANDLE,
) -> Result<(), String> {
    use cudarc::driver::{self, sys};
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };
    driver::result::init().map_err(|e| format!("CUDA init: {e}"))?;
    let count =
        driver::result::device::get_count().map_err(|e| format!("CUDA device count: {e}"))?;
    for ordinal in 0..count {
        let dev = driver::result::device::get(ordinal).map_err(|e| format!("CUDA device: {e}"))?;
        let uuid = driver::result::device::get_uuid(dev).map_err(|e| format!("CUDA UUID: {e}"))?;
        if unsafe { std::slice::from_raw_parts(uuid.bytes.as_ptr(), 16) }
            .iter()
            .map(|b| *b as u8)
            .ne(id.device_uuid)
        {
            continue;
        }
        println!(
            "CUDA_SEMAPHORE_MATCH ordinal={ordinal} uuid={:02x?}",
            id.device_uuid
        );
        let mut ctx = std::ptr::null_mut();
        let rc = unsafe { sys::cuCtxCreate_v4(&mut ctx, std::ptr::null_mut(), 0, dev) };
        if rc != sys::CUresult::CUDA_SUCCESS {
            return Err(format!("CUDA semaphore context create: {rc:?}"));
        }
        let desc: sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC = sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st {
            type_: sys::CUexternalSemaphoreHandleType_enum::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32,
            handle: sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1 {
                win32: sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1__bindgen_ty_1 {
                    handle: handle as *mut std::ffi::c_void,
                    name: std::ptr::null(),
                },
            },
            flags: 0,
            reserved: [0; 16],
        };
        // CUDA documentation: NT HANDLE ownership is NOT transferred on import.
        // Caller therefore closes exported handle after this returns.
        let mut sem = std::ptr::null_mut();
        let rc = unsafe { sys::cuImportExternalSemaphore(&mut sem, &desc) };
        let result = if rc != sys::CUresult::CUDA_SUCCESS {
            Err(format!("cuImportExternalSemaphore: {rc:?}"))
        } else {
            println!("CUDA_SEMAPHORE_IMPORT result=ok handle={sem:p}");
            let sems = [sem];
            let wait: sys::CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS = unsafe { std::mem::zeroed() };
            // Vulkan queue signal completed its fence before this CUDA wait is enqueued.
            let wait_rc = unsafe {
                sys::cuWaitExternalSemaphoresAsync(sems.as_ptr(), &wait, 1, std::ptr::null_mut())
            };
            let sync = if wait_rc == sys::CUresult::CUDA_SUCCESS {
                unsafe { sys::cuCtxSynchronize() }
            } else {
                wait_rc
            };
            let signal: sys::CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS = unsafe { std::mem::zeroed() };
            let signal_rc = if sync == sys::CUresult::CUDA_SUCCESS {
                unsafe { sys::cuSignalExternalSemaphoresAsync(sems.as_ptr(), &signal, 1, std::ptr::null_mut()) }
            } else {
                sync
            };
            let signal_sync = if signal_rc == sys::CUresult::CUDA_SUCCESS {
                unsafe { sys::cuCtxSynchronize() }
            } else {
                signal_rc
            };
            let destroy_sem = unsafe { sys::cuDestroyExternalSemaphore(sem) };
            if wait_rc != sys::CUresult::CUDA_SUCCESS
                || sync != sys::CUresult::CUDA_SUCCESS
                || signal_rc != sys::CUresult::CUDA_SUCCESS
                || signal_sync != sys::CUresult::CUDA_SUCCESS
                || destroy_sem != sys::CUresult::CUDA_SUCCESS
            {
                Err(format!(
                    "CUDA semaphore wait={wait_rc:?} wait_sync={sync:?} signal={signal_rc:?} signal_sync={signal_sync:?} destroy={destroy_sem:?}"
                ))
            } else {
                println!("CUDA_SEMAPHORE_VULKAN_HANDOFF wait_sync=ok signal_sync=ok destroyed=true");
                Ok(())
            }
        };
        let destroy_ctx = unsafe { sys::cuCtxDestroy_v2(ctx) };
        if destroy_ctx != sys::CUresult::CUDA_SUCCESS {
            return Err(format!("CUDA semaphore context destroy: {destroy_ctx:?}"));
        }
        return result;
    }
    Err("no CUDA device UUID matches Vulkan physical device".into())
}
