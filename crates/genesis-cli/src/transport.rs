//! Authenticated, bounded JSON RPC over loopback TCP.
use hmac::{Hmac, Mac};
use serde_json::Value;
use sha2::Sha256;
use std::{
    io::{Read, Write},
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    time::Duration,
};

type HmacSha256 = Hmac<Sha256>;
const VERSION: u8 = 1;
const MAX_FRAME: usize = 1024 * 1024;
const NONCE_LEN: usize = 32;
const TAG_LEN: usize = 32;
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const LABEL_CHALLENGE: &[u8] = b"genesis-transport-v1/server-challenge";
const LABEL_REQUEST: &[u8] = b"genesis-transport-v1/request";
const LABEL_RESPONSE: &[u8] = b"genesis-transport-v1/response";

#[derive(Debug)]
pub enum TransportError {
    Io(std::io::Error),
    Protocol(&'static str),
    Authentication,
    Json(serde_json::Error),
}
impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "transport I/O: {e}"),
            Self::Protocol(s) => write!(f, "transport protocol: {s}"),
            Self::Authentication => f.write_str("transport authentication failed"),
            Self::Json(e) => write!(f, "transport JSON: {e}"),
        }
    }
}
impl std::error::Error for TransportError {}
impl From<std::io::Error> for TransportError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for TransportError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

/// Bind IPv4 loopback only; port zero requests an ephemeral port.
pub fn bind_loopback(port: u16) -> std::io::Result<TcpListener> {
    TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port))
}

/// Authenticated client request. Refuses every non-loopback address before connecting.
pub fn request(addr: SocketAddr, key: &[u8; 32], request: &Value) -> Result<Value, TransportError> {
    if !addr.ip().is_loopback() {
        return Err(TransportError::Protocol("non-loopback address refused"));
    }
    let mut stream = TcpStream::connect_timeout(&addr, IO_TIMEOUT)?;
    if !stream.peer_addr()?.ip().is_loopback() {
        return Err(TransportError::Protocol("connected peer is not loopback"));
    }
    configure(&stream)?;
    let mut server_nonce = [0u8; NONCE_LEN];
    stream.read_exact(&mut server_nonce)?;
    let mut client_nonce = [0u8; NONCE_LEN];
    getrandom::fill(&mut client_nonce)
        .map_err(|_| TransportError::Protocol("secure nonce generation failed"))?;
    let challenge = tag(
        key,
        &[LABEL_CHALLENGE, &[VERSION], &server_nonce, &client_nonce],
    );
    let bytes = serde_json::to_vec(request)?;
    check_len(bytes.len())?;
    let request_tag = tag(
        key,
        &[
            LABEL_REQUEST,
            &[VERSION],
            &server_nonce,
            &client_nonce,
            &bytes,
        ],
    );
    stream.write_all(&[VERSION])?;
    stream.write_all(&client_nonce)?;
    stream.write_all(&challenge)?;
    write_frame(&mut stream, &bytes)?;
    stream.write_all(&request_tag)?;
    let response = read_frame(&mut stream)?;
    let response_tag = read_tag(&mut stream)?;
    verify(
        key,
        &[
            LABEL_RESPONSE,
            &[VERSION],
            &server_nonce,
            &client_nonce,
            &bytes,
            &response,
        ],
        &response_tag,
    )?;
    let _ = request_tag; // Request authenticator is checked server-side as a frame suffix.
    Ok(serde_json::from_slice(&response)?)
}

/// Authenticate one connection, invoke callback once, and return authenticated JSON response.
/// Authentication and framing errors close connection without invoking callback.
pub fn serve_connection<F>(
    stream: &mut TcpStream,
    key: &[u8; 32],
    callback: F,
) -> Result<(), TransportError>
where
    F: FnOnce(Value) -> Value,
{
    configure(stream)?;
    let mut server_nonce = [0u8; NONCE_LEN];
    getrandom::fill(&mut server_nonce)
        .map_err(|_| TransportError::Protocol("secure nonce generation failed"))?;
    stream.write_all(&server_nonce)?;
    let mut header = [0u8; 1 + NONCE_LEN + TAG_LEN];
    stream.read_exact(&mut header)?;
    if header[0] != VERSION {
        return Err(TransportError::Protocol("unsupported protocol version"));
    }
    let client_nonce: [u8; NONCE_LEN] = header[1..1 + NONCE_LEN]
        .try_into()
        .expect("fixed nonce slice");
    verify(
        key,
        &[LABEL_CHALLENGE, &[VERSION], &server_nonce, &client_nonce],
        &header[1 + NONCE_LEN..],
    )?;
    let request = read_frame(stream)?;
    let request_tag = read_tag(stream)?;
    verify(
        key,
        &[
            LABEL_REQUEST,
            &[VERSION],
            &server_nonce,
            &client_nonce,
            &request,
        ],
        &request_tag,
    )?;
    let parsed: Value = serde_json::from_slice(&request)?;
    let response = serde_json::to_vec(&callback(parsed))?;
    check_len(response.len())?;
    let response_tag = tag(
        key,
        &[
            LABEL_RESPONSE,
            &[VERSION],
            &server_nonce,
            &client_nonce,
            &request,
            &response,
        ],
    );
    write_frame(stream, &response)?;
    stream.write_all(&response_tag)?;
    stream.flush()?;
    Ok(())
}

fn configure(stream: &TcpStream) -> std::io::Result<()> {
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    Ok(())
}
fn check_len(n: usize) -> Result<(), TransportError> {
    if n == 0 || n > MAX_FRAME {
        Err(TransportError::Protocol(
            "frame length outside allowed bounds",
        ))
    } else {
        Ok(())
    }
}
fn write_frame(stream: &mut TcpStream, bytes: &[u8]) -> Result<(), TransportError> {
    check_len(bytes.len())?;
    stream.write_all(&(bytes.len() as u32).to_be_bytes())?;
    stream.write_all(bytes)?;
    Ok(())
}
fn read_frame(stream: &mut TcpStream) -> Result<Vec<u8>, TransportError> {
    let mut prefix = [0; 4];
    stream.read_exact(&mut prefix)?;
    let n = u32::from_be_bytes(prefix) as usize;
    check_len(n)?;
    let mut bytes = vec![0; n];
    stream.read_exact(&mut bytes)?;
    Ok(bytes)
}
fn read_tag(stream: &mut TcpStream) -> Result<[u8; TAG_LEN], TransportError> {
    let mut tag = [0; TAG_LEN];
    stream.read_exact(&mut tag)?;
    Ok(tag)
}
fn tag(key: &[u8; 32], parts: &[&[u8]]) -> [u8; TAG_LEN] {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts every key length");
    for p in parts {
        mac.update(p);
    }
    mac.finalize().into_bytes().into()
}
fn verify(key: &[u8; 32], parts: &[&[u8]], received: &[u8]) -> Result<(), TransportError> {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts every key length");
    for p in parts {
        mac.update(p);
    }
    mac.verify_slice(received)
        .map_err(|_| TransportError::Authentication)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        net::TcpListener,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        thread,
    };

    fn roundtrip(client_key: [u8; 32], server_key: [u8; 32]) -> Result<Value, TransportError> {
        let listener = bind_loopback(0).unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, peer) = listener.accept().unwrap();
            assert!(peer.ip().is_loopback());
            serve_connection(&mut stream, &server_key, |v| serde_json::json!({"echo":v}))
        });
        let result = request(addr, &client_key, &serde_json::json!({"tick":9}));
        let server_result = server.join().unwrap();
        if result.is_ok() {
            server_result.unwrap();
        }
        result
    }
    #[test]
    fn authenticated_loopback_request_response() {
        let value = roundtrip([42; 32], [42; 32]).unwrap();
        assert_eq!(value, serde_json::json!({"echo":{"tick":9}}));
    }
    #[test]
    fn wrong_key_is_denied_and_callback_never_runs() {
        let listener = bind_loopback(0).unwrap();
        let addr = listener.local_addr().unwrap();
        let called = Arc::new(AtomicBool::new(false));
        let flag = called.clone();
        let server = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            serve_connection(&mut s, &[1; 32], |_| {
                flag.store(true, Ordering::SeqCst);
                Value::Null
            })
        });
        assert!(request(addr, &[2; 32], &serde_json::json!({"tick":9})).is_err());
        assert!(server.join().unwrap().is_err());
        assert!(!called.load(Ordering::SeqCst));
    }
    #[test]
    fn oversized_frame_rejected_before_allocation() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            read_frame(&mut s)
        });
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .write_all(&((MAX_FRAME as u32) + 1).to_be_bytes())
            .unwrap();
        assert!(matches!(
            server.join().unwrap(),
            Err(TransportError::Protocol(_))
        ));
    }
    #[test]
    fn non_loopback_destination_refused() {
        assert!(matches!(
            request("192.0.2.1:80".parse().unwrap(), &[0; 32], &Value::Null),
            Err(TransportError::Protocol(_))
        ));
    }
}
