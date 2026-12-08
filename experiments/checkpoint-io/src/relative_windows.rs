//! Handle-relative child opens for Windows checkpoint roots.
//! ABI layouts below follow Windows SDK `winternl.h` (OBJECT_ATTRIBUTES,
//! UNICODE_STRING, IO_STATUS_BLOCK) and NtCreateFile documentation.

#![cfg(windows)]

use std::{ffi::c_void, fs::File, io, os::windows::io::FromRawHandle};
use windows_sys::Win32::Foundation::{HANDLE, NTSTATUS};

const FILE_OPEN: u32 = 1;
const FILE_CREATE: u32 = 2;
const FILE_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
const OBJ_CASE_INSENSITIVE: u32 = 0x40;

#[repr(C)]
struct UnicodeString {
    length: u16,
    maximum_length: u16,
    buffer: *mut u16,
}

#[repr(C)]
struct ObjectAttributes {
    length: u32,
    root_directory: HANDLE,
    object_name: *mut UnicodeString,
    attributes: u32,
    security_descriptor: *mut c_void,
    security_qos: *mut c_void,
}

#[repr(C)]
union IoStatusValue {
    status: NTSTATUS,
    pointer: *mut c_void,
}

#[repr(C)]
struct IoStatusBlock {
    value: IoStatusValue,
    information: usize,
}

#[cfg(target_pointer_width = "64")]
const _: [(); 16] = [(); std::mem::size_of::<UnicodeString>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 48] = [(); std::mem::size_of::<ObjectAttributes>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 16] = [(); std::mem::size_of::<IoStatusBlock>()];

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtCreateFile(
        file_handle: *mut HANDLE,
        desired_access: u32,
        object_attributes: *mut ObjectAttributes,
        io_status_block: *mut IoStatusBlock,
        allocation_size: *mut i64,
        file_attributes: u32,
        share_access: u32,
        create_disposition: u32,
        create_options: u32,
        ea_buffer: *mut c_void,
        ea_length: u32,
    ) -> NTSTATUS;
    fn RtlNtStatusToDosError(status: NTSTATUS) -> u32;
    fn NtSetInformationFile(
        file: HANDLE,
        iosb: *mut IoStatusBlock,
        info: *const c_void,
        size: u32,
        class: u32,
    ) -> NTSTATUS;
}

pub(crate) fn rename_no_replace(file: &File, root: HANDLE, name: &str) -> io::Result<()> {
    #[repr(C)]
    struct Rename {
        replace: u8,
        root: HANDLE,
        name_bytes: u32,
        name: [u16; 255],
    }
    if !super::valid_name(name) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid publication name",
        ));
    }
    let mut info = Rename {
        replace: 0,
        root,
        name_bytes: 0,
        name: [0; 255],
    };
    for (i, unit) in name.encode_utf16().enumerate() {
        *info
            .name
            .get_mut(i)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "name too long"))? = unit;
        info.name_bytes += 2;
    }
    let count = std::mem::offset_of!(Rename, name) as u32 + info.name_bytes;
    set_file_info(file, std::ptr::from_ref(&info).cast(), count, 10)
}

pub(crate) fn discard(file: &File) -> io::Result<()> {
    let delete = 1u8;
    set_file_info(file, std::ptr::from_ref(&delete).cast(), 1, 13)
}

fn set_file_info(file: &File, info: *const c_void, size: u32, class: u32) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    let mut iosb = IoStatusBlock {
        value: IoStatusValue { status: 0 },
        information: 0,
    };
    let status =
        unsafe { NtSetInformationFile(file.as_raw_handle(), &mut iosb, info, size, class) };
    if status < 0 {
        return Err(io::Error::from_raw_os_error(
            unsafe { RtlNtStatusToDosError(status) } as i32,
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ChildOpen {
    Existing,
    CreateNew,
}

/// Open/create exactly one child name relative to an already-open directory.
/// The returned File owns the native handle. FILE_OPEN_REPARSE_POINT opens a
/// leaf reparse object itself rather than following it.
pub(crate) fn open_child(root: HANDLE, name: &str, how: ChildOpen) -> io::Result<File> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains(['\\', '/', ':', '\0'])
        || name.chars().any(char::is_control)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "name must be one plain filename",
        ));
    }
    let mut wide: Vec<u16> = name.encode_utf16().collect();
    let byte_len = wide
        .len()
        .checked_mul(2)
        .filter(|n| *n <= u16::MAX as usize)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "name too long"))?;
    wide.push(0);
    let mut unicode = UnicodeString {
        length: byte_len as u16,
        maximum_length: byte_len as u16,
        buffer: wide.as_mut_ptr(),
    };
    let mut attrs = ObjectAttributes {
        length: std::mem::size_of::<ObjectAttributes>() as u32,
        root_directory: root,
        object_name: &mut unicode,
        attributes: OBJ_CASE_INSENSITIVE,
        security_descriptor: std::ptr::null_mut(),
        security_qos: std::ptr::null_mut(),
    };
    let mut handle: HANDLE = std::ptr::null_mut();
    let mut status = IoStatusBlock {
        value: IoStatusValue { status: 0 },
        information: 0,
    };
    let disposition = match how {
        ChildOpen::Existing => FILE_OPEN,
        ChildOpen::CreateNew => FILE_CREATE,
    };
    let access = match how {
        ChildOpen::Existing => 0x8000_0000 | 0x0010_0000,
        ChildOpen::CreateNew => 0x8000_0000 | 0x4000_0000 | 0x0010_0000 | 0x0001_0000,
    };
    let ntstatus = unsafe {
        NtCreateFile(
            &mut handle,
            access,
            &mut attrs,
            &mut status,
            std::ptr::null_mut(),
            0x80,
            0,
            disposition,
            FILE_OPEN_REPARSE_POINT | 0x20,
            std::ptr::null_mut(),
            0,
        )
    };
    if ntstatus < 0 {
        let dos = unsafe { RtlNtStatusToDosError(ntstatus) };
        return Err(io::Error::from_raw_os_error(dos as i32));
    }
    if handle.is_null() || handle as isize == -1 {
        return Err(io::Error::new(
            io::ErrorKind::Other,
            "NtCreateFile succeeded without valid handle",
        ));
    }
    Ok(unsafe { File::from_raw_handle(handle) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        io::Read,
        os::windows::{fs::OpenOptionsExt, io::AsRawHandle},
    };

    fn open_directory(path: &std::path::Path) -> File {
        fs::OpenOptions::new()
            .read(true)
            .share_mode(1 | 2 | 4)
            .custom_flags(0x0200_0000)
            .open(path)
            .unwrap()
    }

    #[test]
    fn opens_child_from_original_parent_after_path_replacement() {
        let temp = tempfile::tempdir().unwrap();
        let parent = temp.path().join("parent");
        fs::create_dir(&parent).unwrap();
        fs::write(parent.join("child.bin"), b"original").unwrap();
        let root = open_directory(&parent);
        let moved = temp.path().join("moved");
        fs::rename(&parent, &moved).unwrap();
        fs::create_dir(&parent).unwrap();
        fs::write(parent.join("child.bin"), b"replacement").unwrap();
        let mut child = open_child(root.as_raw_handle(), "child.bin", ChildOpen::Existing).unwrap();
        let mut bytes = Vec::new();
        child.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"original");
    }

    #[test]
    fn rejects_non_component_names() {
        let temp = tempfile::tempdir().unwrap();
        let root = open_directory(temp.path());
        for invalid in ["", ".", "..", "a/b", "a\\b", "a:b"] {
            assert_eq!(
                open_child(root.as_raw_handle(), invalid, ChildOpen::Existing)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
        }
    }

    #[test]
    fn publication_stays_with_pinned_directory_after_replacement() {
        use std::os::windows::io::IntoRawHandle;
        let temp = tempfile::tempdir().unwrap();
        let parent = temp.path().join("parent");
        fs::create_dir(&parent).unwrap();
        let root = super::super::TrustedRoot {
            handle: open_directory(&parent).into_raw_handle(),
            path: parent.clone(),
        };
        let moved = temp.path().join("moved");
        fs::rename(&parent, &moved).unwrap();
        fs::create_dir(&parent).unwrap();
        fs::write(parent.join("world.bin"), b"other directory").unwrap();
        super::super::publish_immutable(&root, "world.bin", b"checkpoint").unwrap();
        assert_eq!(
            super::super::read_verified(&root, "world.bin", 64).unwrap(),
            b"checkpoint"
        );
        assert_eq!(fs::read(moved.join("world.bin")).unwrap(), b"checkpoint");
        assert_eq!(
            fs::read(parent.join("world.bin")).unwrap(),
            b"other directory"
        );
    }
}
