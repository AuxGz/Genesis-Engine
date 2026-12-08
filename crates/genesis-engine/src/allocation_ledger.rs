//! Checked logical byte-ownership ledger. This module tracks attribution only; it
//! does not observe driver memory or physical residency.

use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct AllocationId(pub u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ReservationId(pub u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum ScratchClass {
    Persistent,
    Tick,
    Transfer,
    Checkpoint,
    Other,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LedgerSnapshot {
    pub allocated_bytes: usize,
    pub reserved_bytes: usize,
    pub live_bytes: usize,
    pub high_water_bytes: usize,
    pub peak_reserved_bytes: usize,
    pub allocation_count: usize,
    pub reservation_count: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LedgerError {
    DuplicateAllocation(AllocationId),
    UnknownAllocation(AllocationId),
    DuplicateReservation(ReservationId),
    UnknownReservation(ReservationId),
    ArithmeticOverflow,
}

impl fmt::Display for LedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for LedgerError {}

#[derive(Clone, Copy)]
struct Allocation {
    bytes: usize,
    class: ScratchClass,
    aliases: usize,
}
#[derive(Clone, Copy)]
struct Reservation {
    bytes: usize,
    class: ScratchClass,
}

#[derive(Clone, Default)]
pub struct AllocationLedger {
    allocations: BTreeMap<AllocationId, Allocation>,
    reservations: BTreeMap<ReservationId, Reservation>,
    high_water_bytes: usize,
    peak_reserved_bytes: usize,
}

impl AllocationLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one owning allocation. Duplicate live identities are rejected.
    pub fn allocate(
        &mut self,
        id: AllocationId,
        bytes: usize,
        class: ScratchClass,
    ) -> Result<(), LedgerError> {
        if self.allocations.contains_key(&id) {
            return Err(LedgerError::DuplicateAllocation(id));
        }
        let before = self.snapshot()?;
        before
            .live_bytes
            .checked_add(bytes)
            .ok_or(LedgerError::ArithmeticOverflow)?;
        let allocated = before
            .allocated_bytes
            .checked_add(bytes)
            .ok_or(LedgerError::ArithmeticOverflow)?;
        self.allocations.insert(
            id,
            Allocation {
                bytes,
                class,
                aliases: 1,
            },
        );
        self.high_water_bytes = self.high_water_bytes.max(allocated);
        Ok(())
    }

    /// Register another owner/view of same backing allocation. Bytes count once.
    pub fn alias(&mut self, id: AllocationId) -> Result<(), LedgerError> {
        let entry = self
            .allocations
            .get_mut(&id)
            .ok_or(LedgerError::UnknownAllocation(id))?;
        entry.aliases = entry
            .aliases
            .checked_add(1)
            .ok_or(LedgerError::ArithmeticOverflow)?;
        Ok(())
    }

    /// Drop one owner. Backing bytes leave ledger only when final alias is released.
    pub fn release(&mut self, id: AllocationId) -> Result<(), LedgerError> {
        let entry = self
            .allocations
            .get_mut(&id)
            .ok_or(LedgerError::UnknownAllocation(id))?;
        if entry.aliases > 1 {
            entry.aliases -= 1;
        } else {
            self.allocations.remove(&id);
        }
        Ok(())
    }

    /// Track a suballocation's lifetime without adding its bytes a second time.
    /// It holds an alias to parent, so parent backing cannot be released early.
    pub fn suballocation(&mut self, parent: AllocationId) -> Result<(), LedgerError> {
        self.alias(parent)
    }
    pub fn release_suballocation(&mut self, parent: AllocationId) -> Result<(), LedgerError> {
        self.release(parent)
    }

    pub fn reserve(
        &mut self,
        id: ReservationId,
        bytes: usize,
        class: ScratchClass,
    ) -> Result<(), LedgerError> {
        if self.reservations.contains_key(&id) {
            return Err(LedgerError::DuplicateReservation(id));
        }
        let before = self.snapshot()?;
        before
            .live_bytes
            .checked_add(bytes)
            .ok_or(LedgerError::ArithmeticOverflow)?;
        let reserved = before
            .reserved_bytes
            .checked_add(bytes)
            .ok_or(LedgerError::ArithmeticOverflow)?;
        self.reservations.insert(id, Reservation { bytes, class });
        self.peak_reserved_bytes = self.peak_reserved_bytes.max(reserved);
        Ok(())
    }

    pub fn release_reservation(&mut self, id: ReservationId) -> Result<(), LedgerError> {
        self.reservations
            .remove(&id)
            .map(|_| ())
            .ok_or(LedgerError::UnknownReservation(id))
    }

    pub fn transaction<T>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> Result<T, LedgerError>,
    ) -> Result<T, LedgerError> {
        let mut staged = self.clone();
        let result = operation(&mut staged)?;
        *self = staged;
        Ok(result)
    }

    pub fn snapshot(&self) -> Result<LedgerSnapshot, LedgerError> {
        let allocated_bytes = self.allocations.values().try_fold(0usize, |n, a| {
            n.checked_add(a.bytes)
                .ok_or(LedgerError::ArithmeticOverflow)
        })?;
        let reserved_bytes = self.reservations.values().try_fold(0usize, |n, r| {
            n.checked_add(r.bytes)
                .ok_or(LedgerError::ArithmeticOverflow)
        })?;
        let live_bytes = allocated_bytes
            .checked_add(reserved_bytes)
            .ok_or(LedgerError::ArithmeticOverflow)?;
        Ok(LedgerSnapshot {
            allocated_bytes,
            reserved_bytes,
            live_bytes,
            high_water_bytes: self.high_water_bytes,
            peak_reserved_bytes: self.peak_reserved_bytes,
            allocation_count: self.allocations.len(),
            reservation_count: self.reservations.len(),
        })
    }

    pub fn live_bytes(&self) -> Result<usize, LedgerError> {
        Ok(self.snapshot()?.live_bytes)
    }

    pub fn class_bytes(&self, class: ScratchClass) -> Result<usize, LedgerError> {
        let a = self
            .allocations
            .values()
            .filter(|x| x.class == class)
            .try_fold(0usize, |n, x| {
                n.checked_add(x.bytes)
                    .ok_or(LedgerError::ArithmeticOverflow)
            })?;
        self.reservations
            .values()
            .filter(|x| x.class == class)
            .try_fold(a, |n, x| {
                n.checked_add(x.bytes)
                    .ok_or(LedgerError::ArithmeticOverflow)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const P: ScratchClass = ScratchClass::Persistent;
    const T: ScratchClass = ScratchClass::Tick;

    #[test]
    fn allocation_reservation_release_and_high_water_are_checked() {
        let mut l = AllocationLedger::new();
        l.allocate(AllocationId(1), 10, P).unwrap();
        l.reserve(ReservationId(2), 7, T).unwrap();
        assert_eq!(
            l.snapshot().unwrap(),
            LedgerSnapshot {
                allocated_bytes: 10,
                reserved_bytes: 7,
                live_bytes: 17,
                high_water_bytes: 10,
                peak_reserved_bytes: 7,
                allocation_count: 1,
                reservation_count: 1
            }
        );
        l.release(AllocationId(1)).unwrap();
        l.release_reservation(ReservationId(2)).unwrap();
        assert_eq!(l.live_bytes().unwrap(), 0);
        assert_eq!(l.snapshot().unwrap().high_water_bytes, 10);
        assert_eq!(l.snapshot().unwrap().peak_reserved_bytes, 7);
    }

    #[test]
    fn high_water_tracks_allocations_not_combined_reservations() {
        let mut ledger = AllocationLedger::new();
        ledger.allocate(AllocationId(1), 10, P).unwrap();
        ledger.reserve(ReservationId(1), 100, T).unwrap();
        assert_eq!(ledger.snapshot().unwrap().live_bytes, 110);
        assert_eq!(ledger.snapshot().unwrap().high_water_bytes, 10);

        ledger.allocate(AllocationId(2), 5, P).unwrap();
        assert_eq!(ledger.snapshot().unwrap().allocated_bytes, 15);
        assert_eq!(ledger.snapshot().unwrap().high_water_bytes, 15);
        ledger.release(AllocationId(2)).unwrap();
        ledger.release(AllocationId(1)).unwrap();
        ledger.allocate(AllocationId(3), 12, P).unwrap();
        assert_eq!(ledger.snapshot().unwrap().high_water_bytes, 15);

        ledger
            .transaction(|staged| {
                staged.allocate(AllocationId(4), 50, P)?;
                staged.reserve(ReservationId(2), 500, T)?;
                Ok(())
            })
            .unwrap();
        assert_eq!(ledger.snapshot().unwrap().high_water_bytes, 62);
        assert_eq!(ledger.snapshot().unwrap().peak_reserved_bytes, 600);
    }

    #[test]
    fn allocation_respects_combined_overflow_even_when_peak_excludes_reserves() {
        let mut l = AllocationLedger::new();
        l.reserve(ReservationId(1), usize::MAX, T).unwrap();
        let before = l.snapshot().unwrap();
        assert_eq!(
            l.allocate(AllocationId(1), 1, P),
            Err(LedgerError::ArithmeticOverflow)
        );
        assert_eq!(l.snapshot().unwrap(), before);
    }

    #[test]
    fn duplicate_unknown_identity_and_overflow_leave_state_unchanged() {
        let mut l = AllocationLedger::new();
        l.allocate(AllocationId(1), usize::MAX, P).unwrap();
        let before = l.snapshot().unwrap();
        assert_eq!(
            l.allocate(AllocationId(1), 1, P),
            Err(LedgerError::DuplicateAllocation(AllocationId(1)))
        );
        assert_eq!(
            l.allocate(AllocationId(2), 1, P),
            Err(LedgerError::ArithmeticOverflow)
        );
        assert_eq!(
            l.release(AllocationId(99)),
            Err(LedgerError::UnknownAllocation(AllocationId(99)))
        );
        assert_eq!(l.snapshot().unwrap(), before);
    }

    #[test]
    fn alias_and_child_lifetimes_count_backing_once_and_pin_parent() {
        let mut l = AllocationLedger::new();
        l.allocate(AllocationId(4), 128, P).unwrap();
        l.alias(AllocationId(4)).unwrap();
        l.suballocation(AllocationId(4)).unwrap();
        assert_eq!(l.snapshot().unwrap().allocated_bytes, 128);
        l.release(AllocationId(4)).unwrap();
        l.release_suballocation(AllocationId(4)).unwrap();
        assert_eq!(l.live_bytes().unwrap(), 128);
        l.release(AllocationId(4)).unwrap();
        assert_eq!(l.live_bytes().unwrap(), 0);
    }

    #[test]
    fn failed_transaction_rolls_back_every_counter() {
        let mut l = AllocationLedger::new();
        l.allocate(AllocationId(1), 5, P).unwrap();
        let before = l.snapshot().unwrap();
        let result: Result<(), LedgerError> = l.transaction(|staged| {
            staged.allocate(AllocationId(2), 9, T)?;
            staged.reserve(ReservationId(3), 1, T)?;
            Err(LedgerError::UnknownAllocation(AllocationId(77)))
        });
        assert_eq!(
            result,
            Err(LedgerError::UnknownAllocation(AllocationId(77)))
        );
        assert_eq!(l.snapshot().unwrap(), before);
        assert_eq!(l.class_bytes(T).unwrap(), 0);
    }

    #[test]
    fn class_totals_combine_owned_and_reserved_bytes() {
        let mut l = AllocationLedger::new();
        l.allocate(AllocationId(1), 11, T).unwrap();
        l.reserve(ReservationId(1), 13, T).unwrap();
        assert_eq!(l.class_bytes(T).unwrap(), 24);
    }
}
