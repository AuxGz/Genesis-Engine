# checkpoint-io Windows prototype

Narrow prototype: open absolute directory path, retain Windows directory handle, reject non-directories and reparse-point roots. `publish_immutable` writes one byte slice capped at 16 MiB through a unique same-directory `create_new` temporary file; flushes, reopens with `FILE_FLAG_OPEN_REPARSE_POINT`, verifies ordinary-file attributes and exact bytes, then uses same-directory `MoveFileExW` without `MOVEFILE_REPLACE_EXISTING` (with `MOVEFILE_WRITE_THROUGH`). Existing target collision fails; original remains unchanged. On publication failure, cleanup attempts removal only for exact temporary name created by this call. Final path is reopened and byte-compared before success.

**Restricted trusted-parent assumption, not sandbox:** caller must select a trusted local filesystem parent and control its namespace and ACLs. Child operations remain path-based, not handle-relative: same-user concurrent path/namespace races remain possible. This does not defeat privileged actors, existing handles, hard links, filter drivers or filesystem-specific behavior. File flush is requested, but directory metadata flush is not performed; successful publication does not guarantee survival of sudden power loss. Fails closed for invalid names, oversize, open/flush/readback/rename/verification errors. Not general run-root containment, arbitrary-path resolution, checkpoint format or engine session API.

Test command from repository root:

```text
cargo +stable-x86_64-pc-windows-gnullvm test --manifest-path experiments/checkpoint-io/Cargo.toml --target x86_64-pc-windows-gnullvm
```

Tests create isolated real scratch directories/files. Junction test attempts `mklink /J`; when junction creation is denied or unavailable, test returns without asserting junction behavior. Unit tests require execution on Windows; cross-compilation is not runtime evidence.
