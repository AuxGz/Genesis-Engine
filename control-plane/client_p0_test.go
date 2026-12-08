package controlplane

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net"
	"testing"
	"time"
)

func TestReadCommandsEncodeV1WireEnvelope(t *testing.T) {
	for _, tc := range []struct {
		command string
		session string
		want    string
	}{
		{"status", "s1", `{"command":{"type":"status"},"request_id":"r1","schema_version":1,"session_id":"s1"}`},
		{"list", "", `{"command":{"type":"list"},"request_id":"r1","schema_version":1}`},
	} {
		q, err := makeRequest(tc.command, tc.session, "r1", time.Now())
		if err != nil {
			t.Fatal(err)
		}
		body, err := json.Marshal(q)
		if err != nil || string(body) != tc.want {
			t.Fatalf("wrong request for %s: %s (%v)", tc.command, body, err)
		}
	}
}

func TestRejectsMalformedResponseEnvelope(t *testing.T) {
	for _, raw := range []string{
		`{}`, `{"ok":true,"schema_version":1}`, `{"schema_version":1,"request_id":"wrong","ok":true}`,
		`{"schema_version":2,"request_id":"x","ok":true}`, `{"schema_version":1,"request_id":"x","ok":true,"error":{"code":"BUSY"}}`,
	} {
		if _, err := parseResponse([]byte(raw), "x"); err == nil {
			t.Fatalf("accepted %s", raw)
		}
	}
}

func TestTypedFailureDoesNotEchoServerText(t *testing.T) {
	const bad = `{"schema_version":1,"request_id":"x","ok":false,"error":{"code":"UNKNOWN_SESSION","message":"private fixture text"}}`
	_, err := parseResponse([]byte(bad), "x")
	if err == nil || err.Error() != "daemon error: UNKNOWN_SESSION" {
		t.Fatalf("did not return a code-only failure")
	}
}

func TestRejectsNoncanonicalAddressBeforeDial(t *testing.T) {
	for _, addr := range []string{"192.0.2.1:9", "127.0.0.2:8765", "[::1]:8765", "localhost:8765", "127.0.0.1:0", "127.0.0.1:00", "127.0.0.1:65536", "127.0.0.1:abc"} {
		if _, err := ParseAddress(addr); err == nil {
			t.Errorf("accepted noncanonical endpoint %s", addr)
		}
	}
}

func TestFrameBoundsBeforeReadAllocation(t *testing.T) {
	for _, length := range []uint32{0, maxFrame + 1} {
		var prefix [4]byte
		binary.BigEndian.PutUint32(prefix[:], length)
		left, right := net.Pipe()
		go func() { defer right.Close(); right.Write(prefix[:]) }()
		if _, err := readFrame(left); err == nil || errors.Is(err, io.EOF) {
			t.Errorf("failed to reject size %d before payload read", length)
		}
		left.Close()
	}
}

func TestCancellationInterruptsWaitingForServerNonce(t *testing.T) {
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	connected := make(chan struct{})
	stop := make(chan struct{})
	defer close(stop)
	go func() {
		conn, err := listener.Accept()
		if err == nil {
			defer conn.Close()
			close(connected)
			<-stop
		}
	}()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	client := &Client{Address: listener.Addr().String(), Timeout: 2 * time.Second}
	actual := make(chan error, 1)
	go func() { _, err := client.List(ctx); actual <- err }()
	select {
	case <-connected:
	case <-time.After(time.Second):
		t.Fatal("client did not connect")
	}
	cancel()
	select {
	case err := <-actual:
		if !errors.Is(err, context.Canceled) {
			t.Fatal("read did not return context cancellation")
		}
	case <-time.After(time.Second):
		t.Fatal("cancellation did not interrupt the connection read")
	}
}
