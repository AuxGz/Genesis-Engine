package controlplane

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"unsafe"

	"golang.org/x/sys/windows"
)

const (
	credentialMax = 65536
	fileAllAccess = 0x001f01ff
)

var errCredential = errors.New("private Windows daemon credential unavailable")

// Load the Rust-issued credential without traversing a filesystem reparse point.
// The trusted Windows drive-letter mapping is the anchor; every filesystem
// component is opened relative to the previous directory's live handle.
func loadLocalCredential(port string, key *[32]byte) error {
	profile := os.Getenv("LOCALAPPDATA")
	dir, err := openCredentialDirectory(profile, "Genesis-Local-"+port)
	if err != nil {
		return errCredential
	}
	defer windows.CloseHandle(dir)
	identity, err := windows.GetCurrentProcessToken().GetTokenUser()
	if err != nil || identity == nil || identity.User.Sid == nil {
		return errCredential
	}
	if !privateCredentialHandle(dir, identity.User.Sid) {
		return errCredential
	}
	fileHandle, err := openChild(dir, "daemon.credential.dpapi", false, windows.GENERIC_READ, windows.FILE_SHARE_READ)
	if err != nil {
		return errCredential
	}
	if !privateCredentialHandle(fileHandle, identity.User.Sid) {
		windows.CloseHandle(fileHandle)
		return errCredential
	}
	runtime.KeepAlive(identity)
	file := os.NewFile(uintptr(fileHandle), "local daemon credential")
	if file == nil {
		windows.CloseHandle(fileHandle)
		return errCredential
	}
	defer file.Close()
	blob, err := io.ReadAll(io.LimitReader(file, credentialMax+1))
	if err != nil || len(blob) < 1 || len(blob) > credentialMax {
		return errCredential
	}
	return decryptLocalCredential(blob, key)
}

func openCredentialDirectory(profile, credentialDir string) (windows.Handle, error) {
	path := filepath.Clean(profile)
	volume := filepath.VolumeName(path)
	if !filepath.IsAbs(path) || len(volume) != 2 || !strings.HasSuffix(volume, ":") || len(path) > 8192 {
		return 0, errCredential
	}
	root := volume + `\`
	name, err := windows.UTF16PtrFromString(root)
	if err != nil {
		return 0, errCredential
	}
	kind := windows.GetDriveType(name)
	if kind != windows.DRIVE_FIXED && kind != windows.DRIVE_REMOVABLE {
		return 0, errCredential
	}
	const sharing = windows.FILE_SHARE_READ | windows.FILE_SHARE_WRITE | windows.FILE_SHARE_DELETE
	current, err := windows.CreateFile(name, windows.FILE_READ_ATTRIBUTES|windows.SYNCHRONIZE, sharing, nil,
		windows.OPEN_EXISTING, windows.FILE_FLAG_BACKUP_SEMANTICS|windows.FILE_FLAG_OPEN_REPARSE_POINT, 0)
	if err != nil {
		return 0, errCredential
	}
	if !normalHandle(current, true) {
		windows.CloseHandle(current)
		return 0, errCredential
	}
	relative := strings.TrimPrefix(path[len(volume):], `\`)
	if relative != "" {
		for _, component := range strings.Split(relative, `\`) {
			next, err := openChild(current, component, true, windows.FILE_READ_ATTRIBUTES, sharing)
			windows.CloseHandle(current)
			if err != nil {
				return 0, errCredential
			}
			current = next
		}
	}
	result, err := openChild(current, credentialDir, true, windows.GENERIC_READ, windows.FILE_SHARE_READ)
	windows.CloseHandle(current)
	return result, err
}

func openChild(parent windows.Handle, child string, directory bool, access, sharing uint32) (windows.Handle, error) {
	if parent == 0 || child == "" || child == "." || child == ".." || strings.ContainsAny(child, `\/:`) {
		return 0, errCredential
	}
	name, err := windows.NewNTUnicodeString(child)
	if err != nil {
		return 0, errCredential
	}
	var attributes windows.OBJECT_ATTRIBUTES
	attributes.Length = uint32(unsafe.Sizeof(attributes))
	attributes.RootDirectory = parent
	attributes.ObjectName = name
	attributes.Attributes = windows.OBJ_CASE_INSENSITIVE | windows.OBJ_DONT_REPARSE
	options := uint32(windows.FILE_SYNCHRONOUS_IO_NONALERT | windows.FILE_OPEN_REPARSE_POINT)
	if directory {
		options |= windows.FILE_DIRECTORY_FILE
	} else {
		options |= windows.FILE_NON_DIRECTORY_FILE
	}
	var handle windows.Handle
	var status windows.IO_STATUS_BLOCK
	err = windows.NtCreateFile(&handle, access|windows.SYNCHRONIZE, &attributes, &status, nil,
		0, sharing, windows.FILE_OPEN, options, 0, 0)
	runtime.KeepAlive(name)
	if err != nil {
		return 0, errCredential
	}
	if !normalHandle(handle, directory) {
		windows.CloseHandle(handle)
		return 0, errCredential
	}
	return handle, nil
}

func normalHandle(handle windows.Handle, directory bool) bool {
	var info windows.ByHandleFileInformation
	return windows.GetFileInformationByHandle(handle, &info) == nil &&
		(info.FileAttributes&windows.FILE_ATTRIBUTE_DIRECTORY != 0) == directory &&
		info.FileAttributes&windows.FILE_ATTRIBUTE_REPARSE_POINT == 0
}

func privateCredentialHandle(handle windows.Handle, user *windows.SID) bool {
	sd, err := windows.GetSecurityInfo(handle, windows.SE_FILE_OBJECT,
		windows.OWNER_SECURITY_INFORMATION|windows.DACL_SECURITY_INFORMATION)
	return err == nil && validCredentialSD(sd, user)
}

func validCredentialSD(sd *windows.SECURITY_DESCRIPTOR, user *windows.SID) bool {
	if sd == nil || user == nil {
		return false
	}
	owner, _, err := sd.Owner()
	if err != nil || owner == nil || !owner.Equals(user) {
		return false
	}
	control, _, err := sd.Control()
	if err != nil || control&windows.SE_DACL_PROTECTED == 0 {
		return false
	}
	acl, defaulted, err := sd.DACL()
	if err != nil || defaulted || acl == nil || acl.AceCount != 1 {
		return false
	}
	var ace *windows.ACCESS_ALLOWED_ACE
	if windows.GetAce(acl, 0, &ace) != nil || ace == nil || ace.Header.AceType != windows.ACCESS_ALLOWED_ACE_TYPE ||
		ace.Header.AceFlags != 0 || ace.Mask != fileAllAccess {
		return false
	}
	want, err := windows.CreateWellKnownSid(windows.WinCreatorOwnerRightsSid)
	if err != nil || int(ace.Header.AceSize) != int(unsafe.Offsetof(ace.SidStart))+want.Len() {
		return false
	}
	actual := (*windows.SID)(unsafe.Pointer(&ace.SidStart))
	ok := actual.IsValid() && actual.Equals(want)
	runtime.KeepAlive(sd)
	return ok
}

func decryptLocalCredential(blob []byte, key *[32]byte) error {
	input := windows.DataBlob{Size: uint32(len(blob)), Data: &blob[0]}
	var output windows.DataBlob
	err := windows.CryptUnprotectData(&input, nil, nil, 0, nil, windows.CRYPTPROTECT_UI_FORBIDDEN, &output)
	runtime.KeepAlive(&input)
	runtime.KeepAlive(blob)
	if output.Data != nil {
		defer windows.LocalFree(windows.Handle(unsafe.Pointer(output.Data)))
	}
	if err != nil || output.Data == nil || output.Size != uint32(len(key)) {
		return errCredential
	}
	plain := unsafe.Slice(output.Data, len(key))
	copy(key[:], plain)
	clear(plain)
	return nil
}
