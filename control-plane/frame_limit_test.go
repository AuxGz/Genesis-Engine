package controlplane

import (
	"encoding/binary"
	"io"
	"testing"
)

type prefixOnly struct {
	calls  int
	length uint32
}

func (p *prefixOnly) Read(dst []byte) (int, error) {
	p.calls++
	if p.calls != 1 || len(dst) != 4 {
		return 0, io.ErrUnexpectedEOF
	}
	binary.BigEndian.PutUint32(dst, p.length)
	return 4, nil
}

func TestMCPFramePolicyRejectsBeforeRequestingPayload(t *testing.T) {
	reader := &prefixOnly{length: (64 << 10) + 1}
	body, err := readFrameBounded(reader, 64<<10)
	if err == nil || body != nil || reader.calls != 1 {
		t.Fatal("oversized result was not rejected at the size prefix")
	}
}
