//! Deterministic CPU reference for validating and grouping unordered contacts.
//!
//! This is a correctness oracle, not a claim about GPU scheduling performance.

use std::collections::HashSet;

/// Unordered contact between two distinct entity indices.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Contact {
    pub a: usize,
    pub b: usize,
}

impl Contact {
    /// Return canonical endpoint order, independent of input orientation.
    pub fn canonical(self) -> Self {
        if self.a <= self.b {
            self
        } else {
            Self {
                a: self.b,
                b: self.a,
            }
        }
    }
}

/// A group of contacts with no shared entity endpoints.
pub type ContactGroup = Vec<Contact>;

/// Validate canonical uniqueness, endpoint bounds, and conflict-free partition.
///
/// `schedule` must contain every input contact exactly once, in canonical form.
pub fn validate_schedule(
    entity_count: usize,
    contacts: &[Contact],
    schedule: &[ContactGroup],
) -> Result<(), String> {
    let mut expected = HashSet::with_capacity(contacts.len());
    for contact in contacts {
        if contact.a >= entity_count || contact.b >= entity_count {
            return Err(format!(
                "contact endpoint out of bounds: ({}, {})",
                contact.a, contact.b
            ));
        }
        if contact.a == contact.b {
            return Err(format!("self-contact is invalid: {}", contact.a));
        }
        let edge = contact.canonical();
        if !expected.insert(edge) {
            return Err(format!(
                "duplicate canonical contact: ({}, {})",
                edge.a, edge.b
            ));
        }
    }

    let mut seen = HashSet::with_capacity(expected.len());
    for (group_index, group) in schedule.iter().enumerate() {
        let mut occupied = HashSet::with_capacity(group.len().saturating_mul(2));
        for contact in group {
            if contact.a >= entity_count || contact.b >= entity_count {
                return Err(format!(
                    "scheduled endpoint out of bounds in group {group_index}"
                ));
            }
            if contact.a >= contact.b {
                return Err(format!(
                    "scheduled contact is not canonical in group {group_index}"
                ));
            }
            if !expected.contains(contact) {
                return Err(format!(
                    "unexpected scheduled contact: ({}, {})",
                    contact.a, contact.b
                ));
            }
            if !seen.insert(*contact) {
                return Err(format!(
                    "scheduled contact appears more than once: ({}, {})",
                    contact.a, contact.b
                ));
            }
            if !occupied.insert(contact.a) || !occupied.insert(contact.b) {
                return Err(format!("conflicting contacts in group {group_index}"));
            }
        }
    }
    if seen != expected {
        return Err("schedule does not partition all contacts".into());
    }
    Ok(())
}

/// Build a bounded deterministic first-fit edge coloring schedule.
///
/// Edges retain input order; each edge enters earliest group with free endpoints.
/// `max_groups` bounds work and output. Returns an error if that bound is exceeded.
pub fn greedy_schedule(
    entity_count: usize,
    contacts: &[Contact],
    max_groups: usize,
) -> Result<Vec<ContactGroup>, String> {
    let mut unique = HashSet::with_capacity(contacts.len());
    for contact in contacts {
        if contact.a >= entity_count || contact.b >= entity_count {
            return Err(format!(
                "contact endpoint out of bounds: ({}, {})",
                contact.a, contact.b
            ));
        }
        if contact.a == contact.b {
            return Err(format!("self-contact is invalid: {}", contact.a));
        }
        if !unique.insert(contact.canonical()) {
            return Err(format!(
                "duplicate canonical contact: ({}, {})",
                contact.canonical().a,
                contact.canonical().b
            ));
        }
    }

    let mut groups: Vec<ContactGroup> = Vec::new();
    let mut occupied: Vec<HashSet<usize>> = Vec::new();
    for &raw in contacts {
        let edge = raw.canonical();
        let slot = occupied
            .iter()
            .position(|vertices| !vertices.contains(&edge.a) && !vertices.contains(&edge.b));
        let index = match slot {
            Some(index) => index,
            None if groups.len() < max_groups => {
                groups.push(Vec::new());
                occupied.push(HashSet::new());
                groups.len() - 1
            }
            None => return Err(format!("schedule exceeds max_groups ({max_groups})")),
        };
        groups[index].push(edge);
        occupied[index].insert(edge.a);
        occupied[index].insert(edge.b);
    }
    validate_schedule(entity_count, contacts, &groups)?;
    Ok(groups)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_schedule_is_canonical_deterministic_and_conflict_free() {
        let edges = [
            Contact { a: 2, b: 0 },
            Contact { a: 1, b: 2 },
            Contact { a: 4, b: 3 },
        ];
        let schedule = greedy_schedule(5, &edges, 3).unwrap();
        assert_eq!(schedule, greedy_schedule(5, &edges, 3).unwrap());
        assert_eq!(
            schedule[0],
            vec![Contact { a: 0, b: 2 }, Contact { a: 3, b: 4 }]
        );
        validate_schedule(5, &edges, &schedule).unwrap();
    }

    #[test]
    fn rejects_reversed_duplicate_input_and_out_of_bounds() {
        assert!(greedy_schedule(3, &[Contact { a: 0, b: 1 }, Contact { a: 1, b: 0 }], 3).is_err());
        assert!(greedy_schedule(2, &[Contact { a: 0, b: 2 }], 3).is_err());
    }

    #[test]
    fn rejects_conflict_missing_edge_and_schedule_duplicates() {
        let edges = [Contact { a: 0, b: 1 }, Contact { a: 1, b: 2 }];
        assert!(
            validate_schedule(3, &edges, &[edges.iter().map(|e| e.canonical()).collect()]).is_err()
        );
        assert!(validate_schedule(3, &edges, &[vec![Contact { a: 0, b: 1 }]]).is_err());
        assert!(
            validate_schedule(
                3,
                &[edges[0]],
                &[vec![edges[0].canonical(), edges[0].canonical()]]
            )
            .is_err()
        );
    }

    #[test]
    fn group_limit_is_enforced_and_empty_schedule_is_valid() {
        let edges = [Contact { a: 0, b: 1 }, Contact { a: 0, b: 2 }];
        assert!(greedy_schedule(3, &edges, 1).is_err());
        assert_eq!(
            greedy_schedule(0, &[], 0).unwrap(),
            Vec::<ContactGroup>::new()
        );
    }
}
