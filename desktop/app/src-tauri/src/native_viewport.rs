//! Native child window owned by the primary Tauri HWND. Kept hidden until a
//! Vulkan consumer can present alongside the WebView without covering controls.
use std::{ffi::c_void, io, ptr};

type Hwnd = *mut c_void;
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
}
const WS_CHILD: u32 = 0x4000_0000;
const WS_CLIPSIBLINGS: u32 = 0x0400_0000;
const SWP_NOZORDER: u32 = 0x0004;
const SWP_NOACTIVATE: u32 = 0x0010;

#[repr(C)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[link(name = "user32")]
unsafe extern "system" {
    fn CreateWindowExW(
        ex_style: u32,
        class: *const u16,
        title: *const u16,
        style: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        parent: Hwnd,
        menu: *mut c_void,
        instance: *mut c_void,
        param: *mut c_void,
    ) -> Hwnd;
    fn DestroyWindow(window: Hwnd) -> i32;
    fn GetClientRect(window: Hwnd, rect: *mut Rect) -> i32;
    fn SetWindowPos(window: Hwnd, after: Hwnd, x: i32, y: i32, w: i32, h: i32, flags: u32) -> i32;
}

pub(crate) fn attach(window: &tauri::WebviewWindow) -> Result<(), Box<dyn std::error::Error>> {
    let parent = window.hwnd()?.0 as Hwnd;
    let instance = unsafe { GetModuleHandleW(ptr::null()) };
    if instance.is_null() {
        return Err(io::Error::last_os_error().into());
    }
    let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
    let label: Vec<u16> = "GENESIS.NativeViewport\0".encode_utf16().collect();
    // SAFETY: invoked in Tauri setup on the HWND owner thread. STATIC is a system window class.
    let child = unsafe {
        CreateWindowExW(
            0,
            class.as_ptr(),
            label.as_ptr(),
            WS_CHILD | WS_CLIPSIBLINGS,
            0,
            0,
            1,
            1,
            parent,
            ptr::null_mut(),
            instance,
            ptr::null_mut(),
        )
    };
    if child.is_null() {
        return Err(io::Error::last_os_error().into());
    }
    if let Err(e) = resize(parent, child) {
        unsafe { DestroyWindow(child) };
        return Err(e.into());
    }
    let probe = unsafe {
        super::vulkan_surface::probe(super::vulkan_surface::BorrowedWin32Window {
            hwnd: child as isize,
            hinstance: instance as isize,
        })
    };
    match probe {
        Ok(family) => eprintln!(
            "GENESIS native viewport Vulkan surface ready: graphics_present_family={family}"
        ),
        Err(error) => {
            unsafe { DestroyWindow(child) };
            return Err(io::Error::other(error).into());
        }
    }
    // The parent HWND automatically owns native child destruction. Resize events
    // are dispatched by the Tauri window event loop, not by a renderer thread.
    let (parent, child) = (parent as usize, child as usize);
    window.on_window_event(move |event| {
        if matches!(
            event,
            tauri::WindowEvent::Resized(_) | tauri::WindowEvent::ScaleFactorChanged { .. }
        ) {
            if let Err(error) = resize(parent as Hwnd, child as Hwnd) {
                eprintln!("GENESIS native viewport extent update: {error}");
            }
        }
    });
    Ok(())
}

fn resize(parent: Hwnd, child: Hwnd) -> io::Result<()> {
    let mut rect = Rect {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    if unsafe { GetClientRect(parent, &mut rect) } == 0 {
        return Err(io::Error::last_os_error());
    }
    // Hidden surface tracks the parent extent. Visible viewport placement is
    // deferred until it has measured DOM bounds and a real swapchain.
    if unsafe {
        SetWindowPos(
            child,
            ptr::null_mut(),
            0,
            0,
            rect.right.max(1),
            rect.bottom.max(1),
            SWP_NOACTIVATE | SWP_NOZORDER,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
