use crate::{Credential, Error};
use std::{ffi::OsStr, os::windows::ffi::OsStrExt, path::Path};
use windows_sys::Win32::{
    Foundation::{CloseHandle, GENERIC_WRITE, GetLastError, INVALID_HANDLE_VALUE, LocalFree},
    Security::Cryptography::{
        CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptProtectData, CryptUnprotectData,
    },
    Security::{
        Authorization::{ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1},
        SECURITY_ATTRIBUTES,
    },
    Storage::FileSystem::{
        CREATE_NEW, CreateDirectoryW, CreateFileW, FILE_ATTRIBUTE_HIDDEN, FILE_ATTRIBUTE_NORMAL,
        FILE_FLAG_WRITE_THROUGH, WriteFile,
    },
};

const FILE_NAME: &str = "daemon.credential.dpapi";
fn wide(value: &OsStr) -> Vec<u16> {
    value.encode_wide().chain(Some(0)).collect()
}

fn security() -> Result<(SECURITY_ATTRIBUTES, *mut core::ffi::c_void), Error> {
    let sddl = wide(OsStr::new("D:P(A;;FA;;;OW)"));
    let mut descriptor = core::ptr::null_mut();
    let ok = unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl.as_ptr(),
            SDDL_REVISION_1,
            &mut descriptor,
            core::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return Err(Error::Platform(unsafe { GetLastError() }));
    }
    Ok((
        SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: descriptor,
            bInheritHandle: 0,
        },
        descriptor,
    ))
}

pub(super) fn create(directory: &Path) -> Result<Credential, Error> {
    let (mut sa, descriptor) = security()?;
    let dir = wide(directory.as_os_str());
    let made = unsafe { CreateDirectoryW(dir.as_ptr(), &mut sa) };
    if made == 0 {
        let error = unsafe { GetLastError() };
        if error == 183 {
            unsafe {
                LocalFree(descriptor);
            }
            return Err(Error::CredentialAlreadyExists);
        } else {
            unsafe {
                LocalFree(descriptor);
            }
            return Err(Error::Platform(error));
        }
    }
    let path = wide(directory.join(FILE_NAME).as_os_str());
    let handle = unsafe {
        CreateFileW(
            path.as_ptr(),
            GENERIC_WRITE,
            0,
            &mut sa,
            CREATE_NEW,
            FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_NORMAL | FILE_FLAG_WRITE_THROUGH,
            core::ptr::null_mut(),
        )
    };
    unsafe {
        LocalFree(descriptor);
    }
    if handle == INVALID_HANDLE_VALUE {
        let error = unsafe { GetLastError() };
        return if error == 80 || error == 183 {
            Err(Error::CredentialAlreadyExists)
        } else {
            Err(Error::Platform(error))
        };
    }
    let mut secret = [0u8; 32];
    if let Err(e) = getrandom::fill(&mut secret) {
        unsafe {
            CloseHandle(handle);
        }
        let _ = std::fs::remove_file(directory.join(FILE_NAME));
        return Err(Error::Io(std::io::Error::other(e.to_string())));
    }
    let input = CRYPT_INTEGER_BLOB {
        cbData: secret.len() as u32,
        pbData: secret.as_mut_ptr(),
    };
    let mut output = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: core::ptr::null_mut(),
    };
    let ok = unsafe {
        CryptProtectData(
            &input,
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut output,
        )
    };
    if ok == 0 {
        let e = unsafe { GetLastError() };
        unsafe {
            CloseHandle(handle);
        }
        let _ = std::fs::remove_file(directory.join(FILE_NAME));
        return Err(Error::Platform(e));
    }
    let mut written = 0;
    let length = output.cbData;
    let ok = unsafe {
        WriteFile(
            handle,
            output.pbData,
            length,
            &mut written,
            core::ptr::null_mut(),
        )
    };
    unsafe {
        LocalFree(output.pbData.cast());
        CloseHandle(handle);
    }
    if ok == 0 || written != length {
        let e = unsafe { GetLastError() };
        let _ = std::fs::remove_file(directory.join(FILE_NAME));
        return Err(Error::Platform(e));
    }
    Ok(Credential(secret))
}

// Accept exactly the protected owner-rights DACL that create() installs.
fn private_handle(handle: windows_sys::Win32::Foundation::HANDLE) -> bool {
    use windows_sys::Win32::Security::{Authorization::*, *};
    unsafe {
        let mut sd = std::ptr::null_mut();
        let mut owner = std::ptr::null_mut();
        if GetSecurityInfo(
            handle,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &mut owner,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut sd,
        ) != 0
        {
            return false;
        }
        let mut token = [0usize; 128];
        let mut size = 0;
        let token_ok = GetTokenInformation(
            (-4isize) as _,
            TokenUser,
            token.as_mut_ptr().cast(),
            std::mem::size_of_val(&token) as u32,
            &mut size,
        ) != 0;
        let own = token_ok
            && !owner.is_null()
            && EqualSid(owner, (*(token.as_ptr() as *const TOKEN_USER)).User.Sid) != 0;
        let mut text = std::ptr::null_mut();
        let mut len = 0;
        let ok = ConvertSecurityDescriptorToStringSecurityDescriptorW(
            sd,
            SDDL_REVISION_1,
            DACL_SECURITY_INFORMATION,
            &mut text,
            &mut len,
        ) != 0;
        let private = ok
            && !text.is_null()
            && String::from_utf16_lossy(std::slice::from_raw_parts(text, len as usize))
                .trim_end_matches('\0')
                == "D:P(A;;FA;;;OW)";
        if !text.is_null() {
            LocalFree(text.cast());
        }
        LocalFree(sd);
        own && private
    }
}

pub(super) fn load(directory: &Path) -> Result<Credential, Error> {
    use std::{
        fs::OpenOptions,
        io::Read,
        os::windows::{
            fs::{MetadataExt, OpenOptionsExt},
            io::AsRawHandle,
        },
    };
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ,
    };
    let open = |p: &Path| {
        OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(p)
    };
    let dir = open(directory)?;
    let dm = dir.metadata()?;
    if !dm.is_dir() || dm.file_attributes() & 0x400 != 0 || !private_handle(dir.as_raw_handle()) {
        return Err(Error::InvalidCredential);
    }
    let file = open(&directory.join(FILE_NAME))?;
    let fm = file.metadata()?;
    if !fm.is_file() || fm.file_attributes() & 0x400 != 0 || !private_handle(file.as_raw_handle()) {
        return Err(Error::InvalidCredential);
    }
    let mut encrypted = Vec::new();
    file.take(65537).read_to_end(&mut encrypted)?;
    if encrypted.is_empty() || encrypted.len() > 65536 {
        return Err(Error::InvalidCredential);
    }
    let input = CRYPT_INTEGER_BLOB {
        cbData: encrypted.len() as u32,
        pbData: encrypted.as_ptr() as *mut u8,
    };
    let mut output = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: core::ptr::null_mut(),
    };
    let ok = unsafe {
        CryptUnprotectData(
            &input,
            core::ptr::null_mut(),
            core::ptr::null(),
            core::ptr::null_mut(),
            core::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut output,
        )
    };
    if ok == 0 {
        return Err(Error::Platform(unsafe { GetLastError() }));
    }
    let result = if output.cbData == 32 && !output.pbData.is_null() {
        let mut secret = [0u8; 32];
        unsafe {
            core::ptr::copy_nonoverlapping(output.pbData, secret.as_mut_ptr(), secret.len());
        }
        Ok(Credential(secret))
    } else {
        Err(Error::InvalidCredential)
    };
    if !output.pbData.is_null() {
        unsafe {
            LocalFree(output.pbData.cast());
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn widened_acl_refused() {
        for file in [true, false] {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("private");
            create(&root).unwrap();
            let target = if file {
                root.join(FILE_NAME)
            } else {
                root.clone()
            };
            assert!(
                std::process::Command::new("icacls.exe")
                    .arg(target)
                    .args(["/grant", "*S-1-1-0:(R)"])
                    .output()
                    .unwrap()
                    .status
                    .success()
            );
            assert!(matches!(load(&root), Err(Error::InvalidCredential)));
        }
    }
    #[test]
    fn exclusive_create_and_owner_only_acl() {
        let root = std::env::temp_dir().join(format!("ipc-auth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let first = create(&root).expect("create credential");
        assert_eq!(first.expose_secret().len(), 32);
        assert!(matches!(create(&root), Err(Error::CredentialAlreadyExists)));
        let loaded = load(&root).expect("load credential");
        assert!(loaded.expose_secret() == first.expose_secret());
        let loaded_again = load(&root).expect("load credential again");
        assert!(loaded_again.expose_secret() == first.expose_secret());
        let status = std::process::Command::new("icacls.exe")
            .arg(&root)
            .output()
            .unwrap();
        let acl = String::from_utf8_lossy(&status.stdout);
        assert!(status.status.success());
        assert!(
            !acl.contains("BUILTIN\\Users"),
            "ACL grants access to built-in Users"
        );
        assert!(!acl.contains("Everyone"), "ACL grants access to Everyone");
        let _ = std::fs::remove_dir_all(root);
    }
}
