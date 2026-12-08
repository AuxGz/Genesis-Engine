//! Windows CUDA import of an OPAQUE_WIN32 Vulkan buffer allocation.
use cudarc::driver::{CudaContext, sys};
use std::{fs::File, os::windows::io::AsRawHandle, ptr, sync::Arc};

/// A mapped external allocation. Vulkan remains the owner of the backing bytes.
/// This object owns the duplicated Windows HANDLE, CUDA import, and CUDA mapping.
pub struct ImportedRenderTarget {
    ctx: Arc<CudaContext>,
    memory: sys::CUexternalMemory,
    address: sys::CUdeviceptr,
    logical_bytes: usize,
    _handle: File,
}

impl ImportedRenderTarget {
    /// # Safety
    /// `handle` must refer to a live OPAQUE_WIN32 Vulkan buffer allocation on
    /// the same physical adapter as `ctx`. The buffer must be bound at offset
    /// zero, and `allocation_bytes` must be the exact Vulkan allocation size.
    /// `logical_bytes` is the accessible VkBuffer size, not the allocation size.
    /// `dedicated` must match the actual Vulkan allocation. The exporter must
    /// keep its device, buffer, and allocation alive until this import drops.
    pub(crate) unsafe fn import(
        ctx: Arc<CudaContext>,
        handle: File,
        allocation_bytes: u64,
        logical_bytes: usize,
        dedicated: bool,
    ) -> Result<Self, String> {
        if logical_bytes == 0
            || !logical_bytes.is_multiple_of(16)
            || u64::try_from(logical_bytes).map_or(true, |n| n > allocation_bytes)
        {
            return Err("invalid external render buffer extent".into());
        }
        ctx.bind_to_thread().map_err(|e| e.to_string())?;
        let descriptor = sys::CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
            type_: sys::CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32,
            handle: sys::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_st__bindgen_ty_1 {
                win32: sys::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_st__bindgen_ty_1__bindgen_ty_1 {
                    handle: handle.as_raw_handle(),
                    name: ptr::null(),
                },
            },
            size: allocation_bytes,
            flags: u32::from(dedicated), // CUDA_EXTERNAL_MEMORY_DEDICATED
            reserved: [0; 16],
        };
        let mut memory = ptr::null_mut();
        check(unsafe { sys::cuImportExternalMemory(&mut memory, &descriptor) })?;
        let mapping = sys::CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
            offset: 0,
            size: logical_bytes as u64,
            flags: 0,
            reserved: [0; 16],
        };
        let mut address = 0;
        if let Err(error) =
            check(unsafe { sys::cuExternalMemoryGetMappedBuffer(&mut address, memory, &mapping) })
        {
            let _ = unsafe { sys::cuDestroyExternalMemory(memory) };
            return Err(error);
        }
        let target = Self {
            ctx,
            memory,
            address,
            logical_bytes,
            _handle: handle,
        };
        if address == 0 || !address.is_multiple_of(16) {
            return Err("external render buffer mapping is not float4-aligned".into());
        }
        Ok(target)
    }

    pub(crate) fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }
    pub(crate) fn words(&self) -> usize {
        self.logical_bytes / size_of::<f32>()
    }
    pub(crate) fn address(&mut self) -> sys::CUdeviceptr {
        self.address
    }
}

impl Drop for ImportedRenderTarget {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            // Publication operates synchronously; graphics ownership is the caller's responsibility.
            unsafe {
                if self.address != 0 {
                    let _ = sys::cuMemFree_v2(self.address);
                }
                let _ = sys::cuDestroyExternalMemory(self.memory);
            }
        }
    }
}

fn check(status: sys::CUresult) -> Result<(), String> {
    if status == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("CUDA external render memory: {status:?}"))
    }
}
