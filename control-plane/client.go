package controlplane

import (
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"

	"io"
	"net"
	"strconv"
	"strings"
	"time"
)

const maxFrame = 1 << 20
const version byte = 1
const ioTimeout = 5 * time.Second

type Client struct {
	Address       string
	key           [32]byte
	Timeout       time.Duration
	ResponseLimit int // Optional stricter max; zero uses the Rust protocol limit.
}

// OpenLocal loads only the Rust credential directory derived from the local port.
func OpenLocal(address string) (*Client, error) {
	addr, err := ParseAddress(address)
	if err != nil {
		return nil, err
	}
	_, port, _ := net.SplitHostPort(addr)
	c := &Client{Address: addr}
	if err := loadLocalCredential(port, &c.key); err != nil {
		return nil, err
	}
	return c, nil
}

// Close clears the client-held key after its requests have finished.
func (c *Client) Close() { clear(c.key[:]) }

func ParseAddress(address string) (string, error) {
	host, port, err := net.SplitHostPort(address)
	n, numErr := strconv.ParseUint(port, 10, 16)
	if err != nil || host != "127.0.0.1" || numErr != nil || n == 0 || strconv.FormatUint(n, 10) != port {
		return "", errors.New("requires 127.0.0.1 and a canonical nonzero port")
	}
	return address, nil
}

func (c *Client) call(ctx context.Context, request map[string]any) (result json.RawMessage, err error) {
	addr, err := ParseAddress(c.Address)
	if err != nil {
		return nil, err
	}
	b, err := json.Marshal(request)
	if err != nil {
		return nil, err
	}
	if len(b) == 0 || len(b) > maxFrame {
		return nil, errors.New("request frame length outside allowed bounds")
	}
	timeout := c.Timeout
	if timeout <= 0 || timeout > ioTimeout {
		timeout = ioTimeout
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	defer func() {
		if err != nil && ctx.Err() != nil {
			err = ctx.Err()
		}
	}()
	d := net.Dialer{}
	conn, err := d.DialContext(ctx, "tcp4", addr)
	if err != nil {
		return nil, err
	}
	defer conn.Close()
	stop := context.AfterFunc(ctx, func() { _ = conn.Close() })
	defer stop()
	peer, ok := conn.RemoteAddr().(*net.TCPAddr)
	if !ok || peer.String() != addr {
		return nil, errors.New("unexpected daemon peer")
	}
	deadline, _ := ctx.Deadline()
	if err = conn.SetDeadline(deadline); err != nil {
		return nil, err
	}
	var server [32]byte
	if _, err = io.ReadFull(conn, server[:]); err != nil {
		return nil, err
	}
	var client [32]byte
	if _, err = rand.Read(client[:]); err != nil {
		return nil, errors.New("secure nonce generation failed")
	}
	challenge := mac(c.key[:], []byte("genesis-transport-v1/server-challenge"), []byte{version}, server[:], client[:])
	tag := mac(c.key[:], []byte("genesis-transport-v1/request"), []byte{version}, server[:], client[:], b)
	var header [65]byte
	header[0] = version
	copy(header[1:33], client[:])
	copy(header[33:], challenge[:])
	if err = writeBytes(conn, header[:]); err != nil {
		return nil, err
	}
	if err = writeFrame(conn, b); err != nil {
		return nil, err
	}
	if err = writeBytes(conn, tag[:]); err != nil {
		return nil, err
	}
	response, err := readFrameBounded(conn, c.ResponseLimit)
	if err != nil {
		return nil, err
	}
	var got [32]byte
	if _, err = io.ReadFull(conn, got[:]); err != nil {
		return nil, err
	}
	want := mac(c.key[:], []byte("genesis-transport-v1/response"), []byte{version}, server[:], client[:], b, response)
	if !hmac.Equal(got[:], want[:]) {
		return nil, errors.New("transport authentication failed")
	}
	id, _ := request["request_id"].(string)
	return parseResponse(response, id)
}

func (c *Client) List(ctx context.Context) (json.RawMessage, error) {
	q, e := makeRequest("list", "", "", time.Now())
	if e != nil {
		return nil, e
	}
	return c.call(ctx, q)
}
func (c *Client) Status(ctx context.Context, sessionID string) (json.RawMessage, error) {
	if strings.TrimSpace(sessionID) == "" {
		return nil, errors.New("session ID required")
	}
	q, e := makeRequest("status", sessionID, "", time.Now())
	if e != nil {
		return nil, e
	}
	return c.call(ctx, q)
}

func makeRequest(command, sessionID, requestID string, _ time.Time) (map[string]any, error) {
	if requestID == "" {
		var id [16]byte
		if _, err := rand.Read(id[:]); err != nil {
			return nil, err
		}
		requestID = hex.EncodeToString(id[:])
	}
	cmd := map[string]any{"type": command}
	q := map[string]any{"schema_version": 1, "request_id": requestID, "command": cmd}
	switch command {
	case "list":
	case "status":
		if len(sessionID) > 21 {
			return nil, errors.New("requires canonical positive session ID")
		}
		digits, ok := strings.CutPrefix(sessionID, "s")
		n, err := strconv.ParseUint(digits, 10, 64)
		if !ok || err != nil || n == 0 || strconv.FormatUint(n, 10) != digits {
			return nil, errors.New("requires canonical positive session ID")
		}
		q["session_id"] = sessionID
	default:
		return nil, errors.New("unsupported read command")
	}
	return q, nil
}

// ServerError exposes a validated code and never echoes untrusted error text.
type ServerError struct{ Code string }

func (e *ServerError) Error() string { return "daemon error: " + e.Code }
func parseResponse(b []byte, id string) (json.RawMessage, error) {
	var v struct {
		Schema    int    `json:"schema_version"`
		RequestID string `json:"request_id"`
		OK        *bool  `json:"ok"`
		Error     *struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(b, &v); err != nil || id == "" || v.Schema != 1 || v.RequestID != id || v.OK == nil {
		return nil, errors.New("invalid daemon response envelope")
	}
	if *v.OK {
		if v.Error != nil {
			return nil, errors.New("successful daemon response contains error")
		}
		return append(json.RawMessage(nil), b...), nil
	}
	if v.Error == nil || !validCode(v.Error.Code) {
		return nil, errors.New("invalid daemon error code")
	}
	return nil, &ServerError{Code: v.Error.Code}
}
func validCode(s string) bool {
	if len(s) == 0 || len(s) > 48 || s[0] < 'A' || s[0] > 'Z' {
		return false
	}
	for _, ch := range s {
		if ch != '_' && (ch < 'A' || ch > 'Z') && (ch < '0' || ch > '9') {
			return false
		}
	}
	return true
}
func mac(key []byte, parts ...[]byte) [32]byte {
	h := hmac.New(sha256.New, key)
	for _, p := range parts {
		_, _ = h.Write(p)
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}
func writeBytes(w io.Writer, b []byte) error {
	n, e := w.Write(b)
	if e == nil && n != len(b) {
		return io.ErrShortWrite
	}
	return e
}
func writeFrame(w io.Writer, b []byte) error {
	if len(b) == 0 || len(b) > maxFrame {
		return errors.New("frame length outside allowed bounds")
	}
	var p [4]byte
	binary.BigEndian.PutUint32(p[:], uint32(len(b)))
	if e := writeBytes(w, p[:]); e != nil {
		return e
	}
	return writeBytes(w, b)
}
func readFrame(r io.Reader) ([]byte, error) {
	return readFrameBounded(r, maxFrame)
}

func readFrameBounded(r io.Reader, limit int) ([]byte, error) {
	if limit <= 0 || limit > maxFrame {
		limit = maxFrame
	}
	var p [4]byte
	if _, e := io.ReadFull(r, p[:]); e != nil {
		return nil, e
	}
	n := binary.BigEndian.Uint32(p[:])
	if n == 0 || n > uint32(limit) {
		return nil, errors.New("frame length outside allowed bounds")
	}
	b := make([]byte, int(n))
	_, e := io.ReadFull(r, b)
	return b, e
}
