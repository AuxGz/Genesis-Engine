//go:build !windows

package controlplane

import "errors"

func loadLocalCredential(_ string, _ *[32]byte) error {
	return errors.New("local daemon credential loading requires Windows DPAPI")
}
