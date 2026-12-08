package controlplane

import (
	"testing"

	"golang.org/x/sys/windows"
)

func TestCredentialDescriptorRequiresExactOwnerRightsACE(t *testing.T) {
	user, err := windows.StringToSid("S-1-5-18") // synthetic descriptor; no live ACL is changed
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, sddl string
		want       bool
	}{
		{"valid", "O:SYD:P(A;;FA;;;OW)", true},
		{"wrong owner", "O:BAD:P(A;;FA;;;OW)", false},
		{"missing DACL", "O:SY", false},
		{"unprotected", "O:SYD:(A;;FA;;;OW)", false},
		{"empty", "O:SYD:P", false},
		{"extra inherited ACE", "O:SYD:P(A;;FA;;;OW)(A;ID;FR;;;WD)", false},
		{"extra deny", "O:SYD:P(D;;FR;;;WD)(A;;FA;;;OW)", false},
		{"wrong SID", "O:SYD:P(A;;FA;;;WD)", false},
		{"wrong access", "O:SYD:P(A;;FR;;;OW)", false},
		{"ACE flags", "O:SYD:P(A;CI;FA;;;OW)", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sd, err := windows.SecurityDescriptorFromString(tc.sddl)
			if err != nil {
				t.Fatal(err)
			}
			if got := validCredentialSD(sd, user); got != tc.want {
				t.Fatalf("credential SD accepted=%t, want %t", got, tc.want)
			}
		})
	}
}

func TestCredentialRejectsMalformedDPAPIWithoutChangingDestination(t *testing.T) {
	var destination [32]byte
	if err := decryptLocalCredential([]byte{1, 2, 3}, &destination); err == nil || destination != [32]byte{} {
		t.Fatal("malformed fixture was accepted or modified the destination")
	}
}
