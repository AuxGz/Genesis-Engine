package controlplane

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"syscall"
	"unsafe"
)

const (
	fileAttributeDirectory = 0x10
	fileAttributeReparse   = 0x400
	openReparsePoint       = 0x00200000
	backupSemantics        = 0x02000000
	credentialMax          = 65536
)

var errCredential = errors.New("private Windows daemon credential unavailable")

// The loader mirrors experiments/ipc-auth/src/windows.rs: hold both no-follow
// handles, validate exact owner and DACL, cap the read, then decrypt in user scope.
func loadLocalCredential(port string, key *[32]byte) error {
	root := os.Getenv("LOCALAPPDATA")
	if !filepath.IsAbs(root) || len(filepath.VolumeName(root)) != 2 {
		return errCredential
	}
	apis, err := newCredentialAPIs()
	if err != nil {
		return err
	}
	directory := filepath.Join(root, "Genesis-Local-"+port)
	dir, err := apis.openPrivate(directory, true)
	if err != nil {
		return err
	}
	defer dir.Close()
	file, err := apis.openPrivate(filepath.Join(directory, "daemon.credential.dpapi"), false)
	if err != nil {
		return err
	}
	defer file.Close()
	blob, err := io.ReadAll(io.LimitReader(file, credentialMax+1))
	if err != nil || len(blob) < 1 || len(blob) > credentialMax {
		return errCredential
	}
	return apis.decrypt(blob, key)
}

type credentialAPIs struct {
	free, getSecurity, getToken, equalSID, toSDDL, unprotect *syscall.LazyProc
}

func newCredentialAPIs() (*credentialAPIs, error) {
	// kernel32 is already loaded by the Windows Go runtime. Resolve other DLLs
	// by the System32 path returned by the operating system, not the cwd or PATH.
	kernel := syscall.NewLazyDLL("kernel32.dll")
	system := kernel.NewProc("GetSystemDirectoryW")
	if system.Find() != nil {
		return nil, errCredential
	}
	var dir [512]uint16
	n, _, _ := system.Call(uintptr(unsafe.Pointer(&dir[0])), uintptr(len(dir)))
	if n == 0 || n >= uintptr(len(dir)) {
		return nil, errCredential
	}
	path := syscall.UTF16ToString(dir[:n])
	if !filepath.IsAbs(path) {
		return nil, errCredential
	}
	advapi := syscall.NewLazyDLL(filepath.Join(path, "advapi32.dll"))
	crypt := syscall.NewLazyDLL(filepath.Join(path, "crypt32.dll"))
	apis := &credentialAPIs{
		kernel.NewProc("LocalFree"), advapi.NewProc("GetSecurityInfo"), advapi.NewProc("GetTokenInformation"),
		advapi.NewProc("EqualSid"), advapi.NewProc("ConvertSecurityDescriptorToStringSecurityDescriptorW"),
		crypt.NewProc("CryptUnprotectData"),
	}
	for _, fn := range []*syscall.LazyProc{apis.free, apis.getSecurity, apis.getToken, apis.equalSID, apis.toSDDL, apis.unprotect} {
		if fn.Find() != nil {
			return nil, errCredential
		}
	}
	return apis, nil
}

func (a *credentialAPIs) openPrivate(path string, directory bool) (*os.File, error) {
	name, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return nil, errCredential
	}
	handle, err := syscall.CreateFile(name, syscall.GENERIC_READ, syscall.FILE_SHARE_READ, nil,
		syscall.OPEN_EXISTING, openReparsePoint|backupSemantics, 0)
	if err != nil {
		return nil, errCredential
	}
	var info syscall.ByHandleFileInformation
	if syscall.GetFileInformationByHandle(handle, &info) != nil ||
		(info.FileAttributes&fileAttributeDirectory != 0) != directory ||
		info.FileAttributes&fileAttributeReparse != 0 || !a.privateHandle(handle) {
		_ = syscall.CloseHandle(handle)
		return nil, errCredential
	}
	file := os.NewFile(uintptr(handle), "local daemon credential")
	if file == nil {
		_ = syscall.CloseHandle(handle)
		return nil, errCredential
	}
	return file, nil
}

func (a *credentialAPIs) privateHandle(handle syscall.Handle) bool {
	var owner, sd unsafe.Pointer
	const daclSecurityInformation = 4
	const ownerSecurityInformation = 1
	r, _, _ := a.getSecurity.Call(uintptr(handle), 1 /* SE_FILE_OBJECT */, ownerSecurityInformation|daclSecurityInformation,
		uintptr(unsafe.Pointer(&owner)), 0, 0, 0, uintptr(unsafe.Pointer(&sd)))
	if r != 0 || sd == nil {
		return false
	}
	defer a.free.Call(uintptr(sd))
	var token [128]uintptr
	var written uint32
	const currentProcessToken = ^uintptr(3) // GetCurrentProcessToken pseudo-handle (-4).
	r, _, _ = a.getToken.Call(currentProcessToken, 1 /* TokenUser */, uintptr(unsafe.Pointer(&token[0])),
		unsafe.Sizeof(token), uintptr(unsafe.Pointer(&written)))
	if r == 0 || owner == nil || token[0] == 0 {
		return false
	}
	r, _, _ = a.equalSID.Call(uintptr(owner), token[0])
	runtime.KeepAlive(&token)
	if r == 0 {
		return false
	}
	var text *uint16
	var count uint32
	r, _, _ = a.toSDDL.Call(uintptr(sd), 1, daclSecurityInformation, uintptr(unsafe.Pointer(&text)), uintptr(unsafe.Pointer(&count)))
	if text != nil {
		defer a.free.Call(uintptr(unsafe.Pointer(text)))
	}
	return r != 0 && text != nil && count > 0 && count <= 128 &&
		syscall.UTF16ToString(unsafe.Slice(text, int(count))) == "D:P(A;;FA;;;OW)"
}

type dataBlob struct {
	length uint32
	bytes  *byte
}

func (a *credentialAPIs) decrypt(blob []byte, key *[32]byte) error {
	input := dataBlob{length: uint32(len(blob)), bytes: &blob[0]}
	var output dataBlob
	r, _, _ := a.unprotect.Call(uintptr(unsafe.Pointer(&input)), 0, 0, 0, 0,
		1 /* CRYPTPROTECT_UI_FORBIDDEN */, uintptr(unsafe.Pointer(&output)))
	runtime.KeepAlive(blob)
	if output.bytes != nil {
		defer a.free.Call(uintptr(unsafe.Pointer(output.bytes)))
	}
	if r == 0 || output.bytes == nil || output.length != uint32(len(key)) {
		return errCredential
	}
	plain := unsafe.Slice(output.bytes, len(key))
	copy(key[:], plain)
	clear(plain)
	return nil
}
