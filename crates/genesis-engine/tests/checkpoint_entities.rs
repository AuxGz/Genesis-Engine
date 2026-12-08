use genesis_engine::arena::Handle;
use genesis_engine::checkpoint_entities::{EntityRecord, MAX_ENTITY_RECORDS, decode, encode};

fn record(slot: u32) -> EntityRecord {
    EntityRecord {
        handle: Handle {
            slot,
            generation: 2,
        },
        position: [1.0, 2.0, 3.0],
        velocity: [-1.0, 0.5, 4.0],
        radius: 0.25,
        mass: 8.0,
    }
}

#[test]
fn logical_entity_records_round_trip_canonically() {
    let records = vec![record(9), record(2)];
    let bytes = encode(&records).unwrap();
    let decoded = decode(&bytes).unwrap();
    assert_eq!(decoded, [record(2), record(9)]);
    assert_eq!(encode(&[record(2), record(9)]).unwrap(), bytes);
    assert_eq!(encode(&decoded).unwrap(), bytes);
}

#[test]
fn rejects_duplicate_live_handle_identity() {
    let mut other_generation = record(4);
    other_generation.handle.generation += 1;
    assert!(
        encode(&[record(4), other_generation])
            .unwrap_err()
            .contains("duplicate")
    );
}

#[test]
fn rejects_invalid_values_and_malformed_bounded_payloads() {
    let mut invalid = record(1);
    invalid.position[0] = f32::NAN;
    assert!(encode(&[invalid]).is_err());
    let valid = encode(&[record(1)]).unwrap();
    assert!(decode(&valid[..valid.len() - 1]).is_err());
    let mut trailing = valid.clone();
    trailing.push(0);
    assert!(decode(&trailing).is_err());
    assert!(encode(&vec![record(0); MAX_ENTITY_RECORDS + 1]).is_err());
}
