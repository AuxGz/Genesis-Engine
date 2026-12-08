//! Windows checkpoint-root handle prototype. This is not a sandbox.

#[cfg(not(windows))]
compile_error!("checkpoint-io prototype requires Windows");

mod relative_windows;

use std::{
    io::{Read, Seek, Write},
    os::windows::ffi::OsStrExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);
pub const MAX_PUBLICATION_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_VERIFIED_READ_BYTES: usize = 16 * 1024 * 1024;
use thiserror::Error;
use windows_sys::Win32::{
    Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE},
    Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, CreateFileW, FILE_ATTRIBUTE_DIRECTORY,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
        FILE_SHARE_READ, FILE_SHARE_WRITE, GetFileInformationByHandle, GetFinalPathNameByHandleW,
        OPEN_EXISTING,
    },
};

#[derive(Debug, Error)]
pub enum RootError {
    #[error("root path must be absolute")]
    NotAbsolute,
    #[error("failed to open root handle: {0}")]
    Open(#[source] std::io::Error),
    #[error("failed to inspect root handle: {0}")]
    Inspect(#[source] std::io::Error),
    #[error("root handle is not a directory")]
    NotDirectory,
    #[error("root is a reparse point")]
    ReparsePoint,
}

#[derive(Debug, Error)]
pub enum PublishError {
    #[error("publication exceeds configured byte limit")]
    TooLarge,
    #[error("failed to create unique sibling temporary file: {0}")]
    TempCreate(#[source] std::io::Error),
    #[error("failed to write or flush temporary file: {0}")]
    Write(#[source] std::io::Error),
    #[error("temporary file is not an ordinary file")]
    NotOrdinaryFile,
    #[error("temporary readback differs from requested bytes")]
    ReadbackMismatch,
    #[error("atomic no-replace publication failed: {0}")]
    Publish(#[source] std::io::Error),
    #[error("published file could not be verified: {0}")]
    Verify(#[source] std::io::Error),
    #[error("published bytes differ from requested bytes")]
    VerifyMismatch,
}

#[derive(Debug, Error)]
pub enum ReadError {
    #[error("checkpoint name must be one plain filename")]
    InvalidName,
    #[error("checkpoint exceeds configured byte limit")]
    TooLarge,
    #[error("opened checkpoint is not an ordinary file")]
    NotOrdinaryFile,
    #[error("opened checkpoint is outside the pinned root")]
    OutsideRoot,
    #[error("checkpoint read failed: {0}")]
    Io(#[source] std::io::Error),
    #[error("checkpoint changed size while reading")]
    Changed,
}

/// Read one bounded ordinary file beneath the pinned root. This verifies containment
/// at open and file size, but does not validate checkpoint framing or checksums.
pub fn read_verified(
    root: &TrustedRoot,
    name: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, ReadError> {
    if !valid_name(name) {
        return Err(ReadError::InvalidName);
    }
    let file =
        relative_windows::open_child(root.handle, name, relative_windows::ChildOpen::Existing)
            .map_err(ReadError::Io)?;
    let raw = file.as_raw_handle() as HANDLE;
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    if unsafe { GetFileInformationByHandle(raw, &mut info) } == 0 {
        return Err(ReadError::Io(std::io::Error::last_os_error()));
    }
    if info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
        return Err(ReadError::NotOrdinaryFile);
    }
    let size = ((info.nFileSizeHigh as u64) << 32) | info.nFileSizeLow as u64;
    let limit = max_bytes.min(MAX_VERIFIED_READ_BYTES) as u64;
    if size > limit {
        return Err(ReadError::TooLarge);
    }
    if !final_path_is_beneath(raw, root.handle)? {
        return Err(ReadError::OutsideRoot);
    }
    let mut bytes = Vec::with_capacity(size as usize);
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(ReadError::Io)?;
    if bytes.len() as u64 != size {
        return Err(ReadError::Changed);
    }
    Ok(bytes)
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains(['\\', '/', ':', '\0'])
        && !name.chars().any(char::is_control)
}

fn final_path(handle: HANDLE) -> Result<String, ReadError> {
    let mut buf = vec![0u16; 32768];
    let n = unsafe { GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), buf.len() as u32, 0) }
        as usize;
    if n == 0 || n >= buf.len() {
        return Err(ReadError::Io(std::io::Error::last_os_error()));
    }
    Ok(String::from_utf16_lossy(&buf[..n]).to_lowercase())
}

fn final_path_is_beneath(file: HANDLE, root: HANDLE) -> Result<bool, ReadError> {
    let parent = final_path(root)?;
    let child = final_path(file)?;
    Ok(child.starts_with(&(parent.trim_end_matches(['\\', '/']).to_owned() + "\\")))
}

/// Publish one bounded immutable byte object. Caller must select a trusted local
/// parent whose namespace and ACLs they control; this is not a sandbox.
/// Creation and no-replace rename are both relative to the pinned handle.
/// FlushFileBuffers is requested, but directory metadata flush
/// and survival across power loss are not guaranteed by this prototype.
pub fn publish_immutable(
    root: &TrustedRoot,
    name: &str,
    bytes: &[u8],
) -> Result<PathBuf, PublishError> {
    if bytes.len() > MAX_PUBLICATION_BYTES {
        return Err(PublishError::TooLarge);
    }
    if !valid_name(name) {
        return Err(PublishError::Publish(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "name must be one plain filename",
        )));
    }
    let directory = root.path();
    let destination = directory.join(name);
    let mut file = loop {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let candidate = format!(".checkpoint-io-{}-{sequence}.tmp", std::process::id());
        match relative_windows::open_child(
            root.handle,
            &candidate,
            relative_windows::ChildOpen::CreateNew,
        ) {
            Ok(file) => break file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(PublishError::TempCreate(error)),
        }
    };
    let result = (|| {
        file.write_all(bytes).map_err(PublishError::Write)?;
        file.flush().map_err(PublishError::Write)?;
        let raw = file.as_raw_handle() as HANDLE;
        if unsafe { FlushFileBuffers(raw) } == 0 {
            return Err(PublishError::Write(std::io::Error::last_os_error()));
        }
        file.rewind().map_err(PublishError::Verify)?;
        let mut temp_readback = Vec::with_capacity(bytes.len());
        (&mut file)
            .take(bytes.len() as u64 + 1)
            .read_to_end(&mut temp_readback)
            .map_err(PublishError::Verify)?;
        if temp_readback != bytes {
            return Err(PublishError::ReadbackMismatch);
        }
        relative_windows::rename_no_replace(&file, root.handle, name)
            .map_err(PublishError::Publish)?;
        Ok(destination.clone())
    })();
    if result.is_err() {
        let _ = relative_windows::discard(&file);
    }
    result
}

use std::os::windows::io::AsRawHandle;
use windows_sys::Win32::Storage::FileSystem::FlushFileBuffers;

/// Retains an opened directory handle, denying new delete/rename opens while held.
///
/// Preconditions: caller selects a trusted, local filesystem parent and controls
/// its namespace and ACLs. This does not protect against privileged actors,
/// existing handles, hard links or filesystem/filter-driver behavior.
/// Do not treat this as a sandbox/containment API.
pub struct TrustedRoot {
    handle: HANDLE,
    path: PathBuf,
}

impl TrustedRoot {
    fn path(&self) -> &Path {
        &self.path
    }
}

impl TrustedRoot {
    pub fn open(path: &Path) -> Result<Self, RootError> {
        if !path.is_absolute() {
            return Err(RootError::NotAbsolute);
        }
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        wide.push(0);
        // Omitting FILE_SHARE_DELETE denies delete/rename sharing for this handle's lifetime.
        let handle = unsafe {
            CreateFileW(
                wide.as_ptr(),
                0,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                std::ptr::null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return Err(RootError::Open(std::io::Error::last_os_error()));
        }
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { GetFileInformationByHandle(handle, &mut info) } == 0 {
            let error = std::io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(RootError::Inspect(error));
        }
        if info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY == 0 {
            unsafe {
                CloseHandle(handle);
            }
            return Err(RootError::NotDirectory);
        }
        if info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            unsafe {
                CloseHandle(handle);
            }
            return Err(RootError::ReparsePoint);
        }
        Ok(Self {
            handle,
            path: path.to_path_buf(),
        })
    }
}
impl Drop for TrustedRoot {
    fn drop(&mut self) {
        unsafe {
            CloseHandle(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn opens_and_retains_real_directory_handle() {
        let dir = tempdir().unwrap();
        let root = TrustedRoot::open(dir.path()).unwrap();
        assert_ne!(root.handle, INVALID_HANDLE_VALUE);
    }

    #[test]
    fn rejects_regular_file() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("ordinary-file");
        fs::write(&file, b"test").unwrap();
        assert!(matches!(
            TrustedRoot::open(&file),
            Err(RootError::NotDirectory)
        ));
    }

    #[test]
    fn publishes_exact_bytes_and_collision_preserves_original() {
        let dir = tempdir().unwrap();
        let root = TrustedRoot::open(dir.path()).unwrap();
        let bytes = b"immutable checkpoint bytes\\0with binary";
        let published = publish_immutable(&root, "snapshot.bin", bytes).unwrap();
        assert_eq!(fs::read(&published).unwrap(), bytes);
        assert!(matches!(
            publish_immutable(&root, "snapshot.bin", b"replacement"),
            Err(PublishError::Publish(_))
        ));
        assert_eq!(fs::read(&published).unwrap(), bytes);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn bounded_read_returns_exact_opened_contents_and_rejects_traversal() {
        let dir = tempdir().unwrap();
        let root = TrustedRoot::open(dir.path()).unwrap();
        fs::write(dir.path().join("snapshot.bin"), b"container bytes").unwrap();
        assert_eq!(
            read_verified(&root, "snapshot.bin", 64).unwrap(),
            b"container bytes"
        );
        assert!(matches!(
            read_verified(&root, "../outside", 64),
            Err(ReadError::InvalidName)
        ));
        assert!(matches!(
            read_verified(&root, "snapshot.bin", 3),
            Err(ReadError::TooLarge)
        ));
    }

    #[test]
    fn bounded_read_reports_truncated_container_bytes_without_claiming_integrity() {
        let dir = tempdir().unwrap();
        let root = TrustedRoot::open(dir.path()).unwrap();
        let path = dir.path().join("snapshot.bin");
        fs::write(&path, b"full container").unwrap();
        fs::write(&path, b"short").unwrap();
        assert_eq!(read_verified(&root, "snapshot.bin", 64).unwrap(), b"short");
    }

    #[test]
    fn rejects_oversized_publication_before_temp_creation() {
        let dir = tempdir().unwrap();
        let root = TrustedRoot::open(dir.path()).unwrap();
        let bytes = vec![0; MAX_PUBLICATION_BYTES + 1];
        assert!(matches!(
            publish_immutable(&root, "too-large.bin", &bytes),
            Err(PublishError::TooLarge)
        ));
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn rejects_junction_when_creation_is_available() {
        let dir = tempdir().unwrap();
        let target = dir.path().join("target");
        fs::create_dir(&target).unwrap();
        let link = dir.path().join("junction");
        let status = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &link.to_string_lossy(),
                &target.to_string_lossy(),
            ])
            .status();
        if !matches!(status, Ok(s) if s.success()) {
            return;
        }
        assert!(matches!(
            TrustedRoot::open(&link),
            Err(RootError::ReparsePoint)
        ));
    }
}
