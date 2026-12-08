//! Checked GPU headroom accounting and reusable, explicitly sized scratch storage.

use crate::allocation_ledger::{AllocationId, AllocationLedger, ScratchClass};
use cudarc::driver::{CudaContext, CudaSlice};
use std::{
    fmt,
    sync::{Arc, Mutex},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetRequest {
    /// Bytes reported free by the driver at preflight time.
    pub driver_free_bytes: usize,
    /// Measured display/driver margin; not arena storage.
    pub driver_display_reserve_bytes: usize,
    /// Future graphics interop and checkpoint staging reservation.
    pub future_interop_checkpoint_reserve_bytes: usize,
    /// Requested reusable workspace size.
    pub scratch_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub driver_free_bytes: usize,
    pub driver_display_reserve_bytes: usize,
    pub future_interop_checkpoint_reserve_bytes: usize,
    pub scratch_reserved_bytes: usize,
    /// Free bytes remaining for other allocations after all reservations.
    pub allocatable_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BudgetError {
    ArithmeticOverflow,
    HeadroomExceeded {
        required_bytes: usize,
        free_bytes: usize,
    },
    DeviceAllocation(String),
    Ledger(String),
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArithmeticOverflow => write!(f, "VRAM budget arithmetic overflow"),
            Self::HeadroomExceeded {
                required_bytes,
                free_bytes,
            } => {
                write!(
                    f,
                    "VRAM headroom exceeded: require {required_bytes} bytes, have {free_bytes}"
                )
            }
            Self::DeviceAllocation(error) => write!(f, "CUDA scratch allocation failed: {error}"),
            Self::Ledger(error) => write!(f, "scratch ledger update failed: {error}"),
        }
    }
}

impl std::error::Error for BudgetError {}

impl Budget {
    pub fn checked(request: BudgetRequest) -> Result<Self, BudgetError> {
        let reserved = request
            .driver_display_reserve_bytes
            .checked_add(request.future_interop_checkpoint_reserve_bytes)
            .and_then(|n| n.checked_add(request.scratch_bytes))
            .ok_or(BudgetError::ArithmeticOverflow)?;
        let allocatable_bytes = request.driver_free_bytes.checked_sub(reserved).ok_or(
            BudgetError::HeadroomExceeded {
                required_bytes: reserved,
                free_bytes: request.driver_free_bytes,
            },
        )?;
        Ok(Self {
            driver_free_bytes: request.driver_free_bytes,
            driver_display_reserve_bytes: request.driver_display_reserve_bytes,
            future_interop_checkpoint_reserve_bytes: request
                .future_interop_checkpoint_reserve_bytes,
            scratch_reserved_bytes: request.scratch_bytes,
            allocatable_bytes,
        })
    }
}

/// Fixed-size reusable workspace. Allocation is explicit and its capacity is reported exactly.
#[derive(Debug)]
pub struct Scratch<T> {
    buffer: Vec<T>,
    reserved_bytes: usize,
}

impl<T: Default + Clone> Scratch<T> {
    pub fn new(elements: usize) -> Result<Self, BudgetError> {
        let reserved_bytes = elements
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(BudgetError::ArithmeticOverflow)?;
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(elements)
            .map_err(|_| BudgetError::ArithmeticOverflow)?;
        buffer.resize(elements, T::default());
        Ok(Self {
            buffer,
            reserved_bytes,
        })
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.buffer
    }
    pub fn as_slice(&self) -> &[T] {
        &self.buffer
    }
    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }
}

/// Reusable CUDA-resident byte workspace. Capacity cannot exceed checked reservation.
pub struct DeviceScratch {
    buffer: CudaSlice<u8>,
    reserved_bytes: usize,
    tracked: Option<ScratchRegistration>,
}

struct ScratchRegistration(Arc<Mutex<AllocationLedger>>, AllocationId);

impl Drop for ScratchRegistration {
    fn drop(&mut self) {
        let mut ledger = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = ledger.release(self.1);
    }
}

impl DeviceScratch {
    /// Allocate scratch without scoped-engine accounting; retained for existing owners.
    pub fn new(ctx: &Arc<CudaContext>, budget: Budget) -> Result<Self, BudgetError> {
        Self::allocate(ctx, budget, None)
    }

    /// Allocate CUDA bytes, then register exactly one owning allocation in ledger.
    /// Views of this value do not register aliases; this owner retains backing lifetime.
    pub fn new_tracked(
        ctx: &Arc<CudaContext>,
        budget: Budget,
        ledger: Arc<Mutex<AllocationLedger>>,
        id: AllocationId,
        class: ScratchClass,
    ) -> Result<Self, BudgetError> {
        Self::allocate(ctx, budget, Some((ledger, id, class)))
    }

    fn allocate(
        ctx: &Arc<CudaContext>,
        budget: Budget,
        tracked: Option<(Arc<Mutex<AllocationLedger>>, AllocationId, ScratchClass)>,
    ) -> Result<Self, BudgetError> {
        let reserved_bytes = budget.scratch_reserved_bytes;
        let stream = ctx.default_stream();
        let buffer = stream
            .alloc_zeros::<u8>(reserved_bytes)
            .map_err(|error| BudgetError::DeviceAllocation(error.to_string()))?;
        stream
            .synchronize()
            .map_err(|error| BudgetError::DeviceAllocation(error.to_string()))?;
        let tracked = if let Some((ledger, id, class)) = tracked {
            ledger
                .lock()
                .map_err(|e| BudgetError::Ledger(e.to_string()))?
                .allocate(id, buffer.len(), class)
                .map_err(|e| BudgetError::Ledger(e.to_string()))?;
            Some(ScratchRegistration(ledger, id))
        } else {
            None
        };
        Ok(Self {
            buffer,
            reserved_bytes,
            tracked,
        })
    }

    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }
    pub fn allocation_id(&self) -> Option<AllocationId> {
        self.tracked.as_ref().map(|entry| entry.1)
    }
    pub fn capacity_bytes(&self) -> usize {
        self.buffer.len()
    }
    /// Exact size of the device allocation, in bytes.
    pub fn allocated_bytes(&self) -> usize {
        self.buffer.len()
    }
    pub fn as_device_slice(&self) -> &CudaSlice<u8> {
        &self.buffer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_measured_headroom_and_scratch() {
        let budget = Budget::checked(BudgetRequest {
            driver_free_bytes: 10_000,
            driver_display_reserve_bytes: 1_000,
            future_interop_checkpoint_reserve_bytes: 2_000,
            scratch_bytes: 3_000,
        })
        .unwrap();
        assert_eq!(budget.allocatable_bytes, 4_000);
        assert_eq!(budget.scratch_reserved_bytes, 3_000);
    }

    #[test]
    fn refuses_reservations_exceeding_free_vram() {
        assert_eq!(
            Budget::checked(BudgetRequest {
                driver_free_bytes: 5,
                driver_display_reserve_bytes: 2,
                future_interop_checkpoint_reserve_bytes: 2,
                scratch_bytes: 2,
            }),
            Err(BudgetError::HeadroomExceeded {
                required_bytes: 6,
                free_bytes: 5
            })
        );
    }

    #[test]
    fn detects_sum_overflow() {
        assert_eq!(
            Budget::checked(BudgetRequest {
                driver_free_bytes: usize::MAX,
                driver_display_reserve_bytes: usize::MAX,
                future_interop_checkpoint_reserve_bytes: 1,
                scratch_bytes: 0,
            }),
            Err(BudgetError::ArithmeticOverflow)
        );
    }

    #[test]
    fn scratch_is_reusable_and_reports_exact_reserved_bytes() {
        let mut scratch = Scratch::<u32>::new(4).unwrap();
        assert_eq!(scratch.reserved_bytes(), 16);
        scratch.as_mut_slice()[2] = 91;
        assert_eq!(scratch.as_slice()[2], 91);
        scratch.as_mut_slice().fill(7);
        assert_eq!(scratch.as_slice(), &[7, 7, 7, 7]);
    }

    #[test]
    fn scratch_registration_removes_its_identity_and_preserves_high_water() {
        let ledger = Arc::new(Mutex::new(AllocationLedger::default()));
        let id = AllocationId(0xA19);
        ledger
            .lock()
            .unwrap()
            .allocate(id, 4096, ScratchClass::Persistent)
            .unwrap();
        let owner = ScratchRegistration(ledger.clone(), id);

        let snapshot = ledger.lock().unwrap().snapshot().unwrap();
        assert_eq!(snapshot.allocated_bytes, 4096);
        assert_eq!(snapshot.live_bytes, 4096);
        assert_eq!(snapshot.allocation_count, 1);

        drop(owner);
        let after_close = ledger.lock().unwrap().snapshot().unwrap();
        assert_eq!(after_close.allocated_bytes, 0);
        assert_eq!(after_close.live_bytes, 0);
        assert_eq!(after_close.allocation_count, 0);
        assert_eq!(after_close.high_water_bytes, 4096);
    }

    #[test]
    fn scratch_size_overflow_is_rejected() {
        assert!(matches!(
            Scratch::<u64>::new(usize::MAX),
            Err(BudgetError::ArithmeticOverflow)
        ));
    }

    #[test]
    #[ignore = "requires real CUDA device"]
    fn cuda_scratch_reserves_exact_bytes_and_reads_zero_sentinel() {
        let ctx = CudaContext::new(0).expect("CUDA device");
        let free = ctx.mem_get_info().expect("device memory info").0;
        let bytes = 64usize;
        let budget = Budget::checked(BudgetRequest {
            driver_free_bytes: free,
            driver_display_reserve_bytes: 0,
            future_interop_checkpoint_reserve_bytes: 0,
            scratch_bytes: bytes,
        })
        .expect("bounded reservation");
        let mut scratch = DeviceScratch::new(&ctx, budget).expect("CUDA allocation");
        assert_eq!(scratch.reserved_bytes(), bytes);
        assert_eq!(scratch.capacity_bytes(), bytes);
        assert_eq!(scratch.allocated_bytes(), bytes);
        let stream = ctx.default_stream();
        let mut sentinel = [255u8; 1];
        stream
            .memcpy_dtoh(&scratch.buffer.slice(0..1), &mut sentinel)
            .expect("read sentinel");
        stream.synchronize().expect("synchronize readback");
        assert_eq!(sentinel, [0]);
        // Retain the same allocation across accesses; no host-side backing is involved.
        stream
            .memcpy_htod(&[37u8], &mut scratch.buffer.slice_mut(0..1))
            .expect("write sentinel");
        stream.synchronize().expect("synchronize write");
        stream
            .memcpy_dtoh(&scratch.buffer.slice(0..1), &mut sentinel)
            .expect("read sentinel again");
        stream.synchronize().expect("synchronize readback");
        assert_eq!(sentinel, [37]);
    }

    #[test]
    #[ignore = "requires real CUDA device"]
    fn cuda_tracked_scratch_accounts_only_owned_bytes_and_releases_on_drop() {
        let ctx = CudaContext::new(0).expect("CUDA device");
        let free = ctx.mem_get_info().unwrap().0;
        let budget = Budget::checked(BudgetRequest {
            driver_free_bytes: free,
            driver_display_reserve_bytes: 0,
            future_interop_checkpoint_reserve_bytes: 0,
            scratch_bytes: 64,
        })
        .unwrap();
        let ledger = Arc::new(Mutex::new(AllocationLedger::default()));
        let snapshot = || ledger.lock().unwrap().snapshot().unwrap();
        let id = AllocationId(7);
        let scratch =
            DeviceScratch::new_tracked(&ctx, budget, ledger.clone(), id, ScratchClass::Persistent)
                .unwrap();
        assert_eq!(scratch.allocation_id(), Some(id));
        assert_eq!(snapshot().allocated_bytes, 64);
        let before = snapshot();
        let independent = ctx.default_stream().alloc_zeros::<u8>(128).unwrap();
        ctx.default_stream().synchronize().unwrap();
        assert_eq!(
            snapshot(),
            before,
            "unrelated CUDA allocation changed owner totals"
        );
        assert!(matches!(
            DeviceScratch::new_tracked(&ctx, budget, ledger.clone(), id, ScratchClass::Persistent),
            Err(BudgetError::Ledger(_))
        ));
        assert_eq!(snapshot(), before);
        drop(scratch);
        assert_eq!(snapshot().allocated_bytes, 0);
        assert_eq!(snapshot().high_water_bytes, 64);
        drop(independent);
        ctx.default_stream().synchronize().unwrap();
    }
}
