//go:build windows && genesis_integration

package controlplane

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
)

type lifecycleEnvelope struct {
	SessionID string `json:"session_id"`
	Revision  uint64 `json:"revision"`
	Tick      string `json:"tick"`
	Data      struct {
		Artifact string            `json:"artifact"`
		State    string            `json:"state"`
		Sessions []json.RawMessage `json:"sessions"`
	} `json:"data"`
}

func TestRustCUDALifecycle(t *testing.T) {
	rust := os.Getenv("GENESIS_TEST_CLI_EXE")
	scratch := os.Getenv("GENESIS_TEST_SCRATCH")
	if !filepath.IsAbs(rust) || !filepath.IsAbs(scratch) {
		t.Fatal("set absolute GENESIS_TEST_CLI_EXE and GENESIS_TEST_SCRATCH")
	}
	profile, err := os.MkdirTemp(scratch, "hybrid-go-lifecycle-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := os.RemoveAll(profile); err != nil {
			t.Error(err)
		}
	})
	t.Setenv("LOCALAPPDATA", profile)
	t.Setenv("TMPDIR", profile)
	t.Setenv("TMP", profile)
	t.Setenv("TEMP", profile)
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	address := listener.Addr().String()
	if err := listener.Close(); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Second)
	defer cancel()
	daemon := exec.CommandContext(ctx, rust, "serve", "--listen", address)
	daemon.Dir = profile
	if err := daemon.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = daemon.Process.Kill(); _ = daemon.Wait() }()

	var client *Client
	for deadline := time.Now().Add(12 * time.Second); time.Now().Before(deadline); time.Sleep(40 * time.Millisecond) {
		candidate, err := OpenLocal(address)
		if err == nil {
			if _, err = candidate.List(ctx); err == nil {
				client = candidate
				break
			}
			candidate.Close()
		}
	}
	if client == nil {
		t.Fatal("authenticated isolated daemon did not become ready")
	}
	defer client.Close()
	must := func(raw json.RawMessage, err error) lifecycleEnvelope {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		var response lifecycleEnvelope
		if err := json.Unmarshal(raw, &response); err != nil {
			t.Fatal(err)
		}
		return response
	}
	conflict := func(_ json.RawMessage, err error) {
		t.Helper()
		var server *ServerError
		if !errors.As(err, &server) || server.Code != "CONFLICT" {
			t.Fatalf("expected CONFLICT, got %v", err)
		}
	}
	readRust := func(id string) lifecycleEnvelope {
		t.Helper()
		readCtx, end := context.WithTimeout(ctx, 8*time.Second)
		defer end()
		cmd := exec.CommandContext(readCtx, rust, "session", "status", "--id", id, "--connect", address, "--json")
		cmd.Dir = profile
		return must(cmd.Output())
	}

	fixture, err := os.ReadFile(filepath.Join("..", "experiments", "phase1-aquatic.json"))
	if err != nil {
		t.Fatal(err)
	}
	created := must(client.Create(ctx, fixture))
	if created.SessionID == "" || created.Tick != "0" || created.Revision != 1 {
		t.Fatal("wrong initial state")
	}
	stepped := must(client.Step(ctx, created.SessionID, created.Revision, 3))
	paused := must(client.Pause(ctx, created.SessionID, stepped.Revision))
	if paused.Tick != "3" || paused.Data.State != "PAUSED" {
		t.Fatal("wrong committed state before save")
	}
	name := "go-lifecycle-v1"
	conflict(client.CheckpointSave(ctx, created.SessionID, created.Revision, name))
	saved := must(client.CheckpointSave(ctx, created.SessionID, paused.Revision, name))
	if saved.Tick != "3" || saved.Data.Artifact != name {
		t.Fatal("wrong checkpoint artifact")
	}
	conflict(client.CheckpointSave(ctx, created.SessionID, paused.Revision, name))
	restored := must(client.CheckpointRestore(ctx, name))
	if restored.SessionID == "" || restored.SessionID == created.SessionID || restored.Tick != "3" {
		t.Fatal("restore did not publish a distinct saved session")
	}
	check := readRust(restored.SessionID)
	if check.SessionID != restored.SessionID || check.Tick != restored.Tick || check.Revision != restored.Revision {
		t.Fatal("Rust CLI disagrees with restored Go session")
	}
	source := readRust(created.SessionID)
	if source.Tick != "3" || source.Revision != paused.Revision {
		t.Fatal("save/restore changed source")
	}
	continued := must(client.Step(ctx, restored.SessionID, restored.Revision, 1))
	if continued.Tick != "4" || readRust(restored.SessionID).Tick != "4" {
		t.Fatal("restored continuation disagrees")
	}
	conflict(client.CloseSession(ctx, restored.SessionID, restored.Revision))
	must(client.CloseSession(ctx, restored.SessionID, continued.Revision))
	must(client.CloseSession(ctx, created.SessionID, source.Revision))
	if len(must(client.List(ctx)).Data.Sessions) != 0 {
		t.Fatal("closed sessions remained live")
	}
	t.Log("Go Create, Step/Pause, immutable checkpoint, restore, continuation and Close verified against Rust CUDA")
}
