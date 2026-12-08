//! Project-local Windows DPAPI credential storage. Secret bytes are never formatted or logged.

#[cfg(not(windows))]
compile_error!("ipc-auth credential storage requires Windows DPAPI");

#[cfg(windows)]
mod windows;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Platform(u32),
    CredentialAlreadyExists,
    InvalidCredential,
}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// Secret is intentionally opaque; callers may expose bytes only to the transport authenticator.
pub struct Credential([u8; 32]);

impl Credential {
    pub fn expose_secret(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Create credential exactly once in `directory`; fails closed if another instance created it.
#[cfg(windows)]
pub fn create(directory: &std::path::Path) -> Result<Credential, Error> {
    windows::create(directory)
}

/// Read and decrypt existing credential from `directory`.
#[cfg(windows)]
pub fn load(directory: &std::path::Path) -> Result<Credential, Error> {
    windows::load(directory)
}
