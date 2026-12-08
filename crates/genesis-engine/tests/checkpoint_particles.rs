use genesis_engine::arena::Handle;
use genesis_engine::checkpoint_particles::{ParticleRecord, decode, encode};

fn particle(slot: u32, generation: u32) -> ParticleRecord {
    ParticleRecord {
        handle: Handle { slot, generation },
        position: [1.0, -2.0, 3.5],
        velocity: [0.25, 0.0, -4.0],
        radius: 0.5,
        mass: 2.0,
    }
}

#[test]
fn fresh_particle_checkpoint_round_trip_uses_canonical_entity_codec() {
    let input = [particle(7, 3), particle(2, 8)];
    let bytes = encode(&input).unwrap();
    assert_eq!(decode(&bytes).unwrap(), [particle(2, 8), particle(7, 3)]);
    assert_eq!(encode(&decode(&bytes).unwrap()).unwrap(), bytes);
}

#[test]
fn rejects_duplicate_and_stale_handle_mappings() {
    let mut duplicate = particle(3, 2);
    duplicate.handle.generation = 9;
    assert!(
        encode(&[particle(3, 2), duplicate])
            .unwrap_err()
            .contains("duplicate")
    );

    let stale = encode(&[particle(1, 1)]).unwrap();
    let mut stale = stale;
    stale[8..12].copy_from_slice(&0_u32.to_le_bytes());
    assert!(decode(&stale).unwrap_err().contains("generation"));
}
