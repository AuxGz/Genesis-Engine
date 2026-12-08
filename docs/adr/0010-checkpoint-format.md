# ADR 0010: Logical checkpoint format and safe persistence

Status: Proposed M5 contract; not implemented or accepted.

## Context and scope

M5 in `docs/PHASE_1.md` requires atomic checkpoints at committed boundaries, version/seed/config/generator/tick/entity and field state/RNG-event counters/intervention history/numerical profile, logical live data only, binary payload plus manifest/checksum, validation before allocation, run-directory sandboxing, and a real restore/continuation experiment. M5 is NOT_STARTED in `docs/STATUS.md`. This ADR defines a minimal persistence contract for a later worker; it does not claim any checkpoint implementation or alter active simulation code.

Checkpoint captures one committed state. It must never serialize raw CUDA pointers, allocator addresses, unused capacity, scratch buffers, or host struct memory. Restore is all-or-nothing: validate file and compatibility first, construct an isolated candidate state, then publish it as a session only after all reads, allocations, uploads, and invariants succeed. Existing session/state remains authoritative on failure.

## Container format: `GENCP001`, format version 1

Use one file with fixed-width little-endian framing followed by canonical UTF-8 JSON manifest and opaque binary payload:

| Offset | Size | Field |
|---|---:|---|
| 0 | 8 | Magic bytes `GENCP001` |
| 8 | 4 | `format_version` (`u32`, initially 1) |
| 12 | 4 | `manifest_len` (`u32`) |
| 16 | 8 | `payload_len` (`u64`) |
| 24 | `manifest_len` | UTF-8 JSON manifest bytes |
| 24 + manifest_len | payload_len | Payload bytes |

No padding, compression, extension records, or trailing bytes in version 1. Integers in framing are little-endian. JSON is UTF-8, no BOM, duplicate object keys forbidden; manifest digest is over the exact bytes stored, so canonical JSON is recommended for reproducible output but parsing must not depend on key order. Unknown required semantics/versions fail closed. Define format evolution by new `format_version`; never reinterpret old bytes.

Manifest is bounded to 64 KiB. Payload is bounded by an explicit configured `max_checkpoint_bytes` (and platform/file-size limits) before read; no universal value is implied by this ADR. Manifest declares exact payload length and SHA-256 digest. SHA-256 detects corruption, not malicious alteration; this format provides no authenticity or encryption.

### Minimal manifest fields

All fields below are required unless explicitly marked optional:

```json
{
  "format_version": 1,
  "payload_codec": "genesis-logical-v1",
  "payload_length": 0,
  "payload_sha256": "64 lowercase hex characters",
  "engine_schema_version": "...",
  "world_laws_version": "...",
  "seed": 0,
  "tick": 0,
  "config": {},
  "generator": {"id": "...", "version": "...", "parameters": {}},
  "numerical_profile": {"id": "...", "version": "...", "determinism": "..."},
  "counts": {"entities": 0, "fields": 0, "rng_streams": 0, "interventions": 0},
  "sections": [
    {"name": "entities", "offset": 0, "length": 0, "count": 0, "codec": "..."}
  ]
}
```

Use actual registered schema/version identifiers, never floating-point version numbers or placeholder values in written checkpoints. `tick` means last fully committed tick. `config` is the complete validated canonical simulation configuration needed to recreate the world, not CLI defaults. Counts and section directory must agree exactly. Section names unique, offsets contiguous and ordered from zero, lengths non-overlapping, and final end exactly `payload_length`. Any future optional field/section needs documented compatibility semantics; unknown required sections reject restore.

## Payload logical schema

Version 1 payload sections use explicit scalar widths, endian, ordering, and layouts specified by `payload_codec`; no native ABI serialization. Sort records by stable logical identity, not current dense GPU order.

- `entities`: active entity records only. Include stable ID and generation/identity namespace, entity kind, all live physical values and flags needed by supported simulation systems, with field units/scales from config/schema. Include ID allocator/free-generation state needed to prevent ID reuse or stale-handle resurrection. Dense slot numbers are not persistent identity; restore may rebuild dense mappings and upload in a different layout.
- `fields`: each registered live field's stable field ID, dimensions, declared units/layout and complete logical values. Include static/derived fields only when required to reproduce the same query or evolution; explicitly label derivable data and regenerate it from recorded generator/version rather than silently omitting non-derivable state.
- `rng_state`: seed plus every mutable RNG stream/counter or event-domain counter that affects future draws. For counter-based Philox, record exact key/domain conventions and each stateful counter; seed alone is insufficient where event/tick progression depends on omitted state.
- `event_state`: pending deterministic events, scheduler/due-system phase, and monotonic sequence counters needed to resume event ordering at the next tick. Empty only when the engine proves no pending or phase state exists at boundary.
- `interventions`: ordered committed intervention/audit history needed by M5 experiment and provenance. Record validated logical commands and their committed tick/sequence/result; do not store credentials or unrelated host paths.

Per-section record encodings and concrete field inventories are integration prerequisites: derive them from implemented runtime schemas, `docs/AGENT_API.md`, and applicable world-law contracts. Do not invent fields for unimplemented biology or systems. If a required live state cannot be enumerated or restored, reject checkpoint capability for that session rather than emit a file that appears resumable.

## Writer and atomic publication

1. Acquire session ownership at a committed tick boundary; quiesce mutation and ensure all work for that tick is complete. Snapshot logical live state and metadata consistently. Do not checkpoint mid-tick or claim success if device readback/synchronization fails.
2. Preflight checked sizes and configured bounds for every section, manifest, total file, host staging, and required device readback. Use bounded readbacks; never serialize capacity or pull state every tick.
3. Write a uniquely named temporary sibling in the destination directory with exclusive creation; ensure it is a regular file and not a reparse point. Write framing, manifest, payload; flush file contents (`FlushFileBuffers` on Windows or equivalent), close, and validate the completed temp by reopening and running the reader checks.
4. Publish using an atomic same-volume replacement operation. On Windows, use `ReplaceFileW` for an existing destination; for first publication use a documented same-directory atomic move/rename with no-replace semantics. Do not implement replacement as delete-then-rename or copy-over. Keep prior valid checkpoint intact if replacement fails. Flush containing directory where supported; document Windows durability limits if directory flush is unavailable.
5. Clean up only the exact owned temp file on failure. A successful result means final path refers to the fully validated new checkpoint; read it back to verify manifest/payload digest and expected tick before reporting success. Atomic visibility does not by itself promise survival of sudden power loss; report durability semantics separately.

Concurrent writers to the same target must be serialized or use distinct immutable checkpoint names; no last-writer-wins ambiguity. Never overwrite or delete a user-selected target until input/path validation and replacement semantics are established.

## Reader: validate before large allocation

Treat checkpoint contents and names as untrusted. Enforce this order:

1. Resolve and validate the requested relative path under the canonical run root (see containment below), open without following a reparse point where platform APIs permit, and inspect the opened handle/file identity. Require a regular file.
2. Read only the fixed 24-byte header. Check magic, supported version, checked integer conversions, manifest length `1..=65536`, payload length against configured maximum, and checked total-size arithmetic. Compare declared total with file size exactly; reject truncation and trailing bytes.
3. Read bounded manifest bytes; validate UTF-8 and JSON shape, reject duplicate keys, validate required fields, version compatibility, string/count/section limits, canonical identifier syntax and exact header/manifest version/length agreement. Do not allocate from untrusted counts before applying configured caps.
4. Validate section directory using checked arithmetic: known/unique names, count caps, exact contiguous ranges, per-section schema/record-size relationships, and exact payload coverage. Reject unsupported codecs and inconsistent entity/field/count metadata.
5. Stream payload through SHA-256 using a fixed bounded buffer; compare exact digest before allocating world/GPU state or creating entity/field arrays. Payload can be reread after verification; if mutable-file races are possible, hold a stable handle and verify file identity/size/last-write metadata, or stage verified bytes in bounded temporary storage. Never trust a second unverified path open.
6. Only after full integrity and compatibility validation, allocate bounded host representations, parse records with per-record validation (finite numbers, legal ranges, unique IDs, valid references), construct isolated candidate resources, then publish atomically to session ownership. Any error drops candidate and leaves current session unchanged.

Hash success is not semantic validity. Validate all decoded values, referential integrity, config, ID uniqueness/generations, dimensions/products, units/scales and scheduler invariants before state publication.

## Run-root containment, Windows paths, symlinks and reparse points

Checkpoint API accepts a checkpoint name or restricted relative path, never an arbitrary absolute path. Reject empty names, `.`/`..` components, rooted/drive/UNC/device paths, alternate data stream syntax (`:`), NUL/control characters, and separators or reserved names outside the documented grammar. Normalize separators before validation; do not rely on string-prefix containment (`run` is not parent of `runner`).

Resolve the configured run root to a canonical absolute directory. For every component beneath it, reject symlinks and Windows reparse points (including junctions and mount points) by inspecting handles/attributes without following them; reject a reparse-point run root unless product policy explicitly establishes a trusted canonical root. Open handles with no-follow/reparse-aware flags and verify final opened-file path/volume identity remains below the run-root handle. Use handle-relative creation/open where available to avoid check-then-open races. Revalidate the target parent and final file handle immediately before replacement. Refuse links/reparse points rather than following them, even when their resolved destination currently remains inside the root. Ensure temp sibling and final destination share the same directory/volume for atomic replace. If platform primitives cannot establish containment under concurrent directory mutation, fail closed and document the unsupported platform; lexical normalization alone is insufficient.

## Continuation evidence and acceptance

A serialized state is a snapshot, not proof of real continuation. M5 worker must provide executable evidence on real supported runtime:

1. Create a seeded fixture with nontrivial entities, fields, RNG/event progress, scheduler state and interventions; capture canonical logical state at committed tick T.
2. Run uninterrupted branch to T+K and record canonical logical state at T+K plus relevant audit/output evidence.
3. Restore checkpoint at T into a fresh session/process, run same K ticks under the same supported deterministic profile, and compare stable IDs, entity values, all fields, tick, future RNG/event outcomes, scheduler phase and intervention/audit semantics. Require exact equality only where the profile guarantees it; otherwise define per-field tolerances and identify nondeterministic fields before testing. Never substitute matching tick/seed or successful file parsing for continuation.
4. Verify exact round-trip logical state immediately at T, then continued state at T+K. Record actual commands, build/commit, OS, GPU/driver/runtime versions, profile, fixture/config/seed, outputs and comparison method. Distinguish CPU codec/unit tests from actual CUDA-backed restore and continuation.
5. Reject corrupt header, truncated/oversized manifest and payload, digest mismatch, malformed/duplicate manifest keys, incompatible versions, invalid counts/offsets, unsupported sections/codecs, non-finite/invalid records, duplicate IDs, path traversal and symlink/reparse escapes. Demonstrate no partial session publication and prior target/state remains usable.
6. Exercise write failure before replacement and replacement failure; show previous checkpoint remains valid. Exercise concurrent/invalid path cases and bounded-allocation limits without exhausting device memory.

Until this evidence exists, report the format as a proposed contract only. This ADR changes no code, `docs/STATUS.md`, or milestone state.