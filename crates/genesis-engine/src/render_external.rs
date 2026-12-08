//! Windows CUDA imports for OPAQUE_WIN32 Vulkan memory and binary semaphores.
use cudarc::driver::{CudaContext, sys};
use std::{fs::File, os::windows::io::AsRawHandle, ptr, sync::Arc};

/// CUDA import of a Vulkan-exported binary OPAQUE_WIN32 semaphore.
/// Owns the duplicate HANDLE and CUDA import; exporter owns Vulkan semaphore.
pub struct ImportedRenderSemaphore {
    ctx: Arc<CudaContext>,
    semaphore: sys::CUexternalSemaphore,
    _handle: File,
}

#[derive(Debug)]
pub enum ExternalRenderError {
    Cuda(String),
    InvalidHandle,
}

impl std::fmt::Display for ExternalRenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cuda(e) => write!(f, "CUDA external render semaphore: {e}"),
            Self::InvalidHandle => f.write_str("null external semaphore handle"),
        }
    }
}
impl std::error::Error for ExternalRenderError {}

impl ImportedRenderSemaphore {
    /// Import an independently owned export handle of a Vulkan binary semaphore.
    ///
    /// # Safety
    /// `handle` must be an OPAQUE_WIN32 semaphore on the same adapter as `ctx`.
    /// The exporter must keep the Vulkan device and semaphore alive until this import
    /// drops and obey the binary semaphore signal/consume order.
    pub unsafe fn import(ctx: Arc<CudaContext>, handle: File) -> Result<Self, ExternalRenderError> {
        if handle.as_raw_handle().is_null() {
            return Err(ExternalRenderError::InvalidHandle);
        }
        ctx.bind_to_thread()
            .map_err(|e| ExternalRenderError::Cuda(e.to_string()))?;
        let descriptor = sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC {
            type_:
                sys::CUexternalSemaphoreHandleType::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32,
            handle: sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1 {
                win32: sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1__bindgen_ty_1 {
                    handle: handle.as_raw_handle(),
                    name: ptr::null(),
                },
            },
            flags: 0,
            reserved: [0; 16],
        };
        let mut semaphore = ptr::null_mut();
        check(unsafe { sys::cuImportExternalSemaphore(&mut semaphore, &descriptor) })
            .map_err(ExternalRenderError::Cuda)?;
        Ok(Self {
            ctx,
            semaphore,
            _handle: handle,
        })
    }

    /// Signal after successful, completed CUDA writes. Do not double-signal a binary semaphore.
    pub fn signal(&self) -> Result<(), ExternalRenderError> {
        self.operate(false)
    }
    /// Consume a release signal that a trusted Vulkan submission has already completed.
    ///
    /// # Safety
    /// The caller must independently establish completion of Vulkan's signal, for
    /// example with a bounded fence wait. CUDA stream synchronization has no timeout.
    /// Do not call this on the simulation owner using a peer-provided acknowledgement.
    pub unsafe fn consume_completed_release(&self) -> Result<(), ExternalRenderError> {
        self.operate(true)
    }
    fn operate(&self, wait: bool) -> Result<(), ExternalRenderError> {
        self.ctx
            .bind_to_thread()
            .map_err(|e| ExternalRenderError::Cuda(e.to_string()))?;
        let op = unsafe {
            if wait {
                sys::cuWaitExternalSemaphoresAsync(
                    &self.semaphore,
                    &std::mem::zeroed(),
                    1,
                    ptr::null_mut(),
                )
            } else {
                sys::cuSignalExternalSemaphoresAsync(
                    &self.semaphore,
                    &std::mem::zeroed(),
                    1,
                    ptr::null_mut(),
                )
            }
        };
        check(op)
            .and_then(|_| check(unsafe { sys::cuStreamSynchronize(ptr::null_mut()) }))
            .map_err(ExternalRenderError::Cuda)
    }
}

impl Drop for ImportedRenderSemaphore {
    fn drop(&mut self) {
        // Operations synchronize the submission stream before returning. Drop
        // must not introduce a separate context-wide synchronization.
        if self.ctx.bind_to_thread().is_ok() {
            let _ = unsafe { sys::cuDestroyExternalSemaphore(self.semaphore) };
        }
    }
}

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
