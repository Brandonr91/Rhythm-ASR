"""Zero-ctypes-leak Windows global hotkey native event filter."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import QAbstractNativeEventFilter

from rhythm_asr.app.constants import (
    HK_COPY,
    HK_LOCK,
    HK_RECAP,
    HK_REPLAY,
    HK_TOGGLE,
    HK_VISIBLE,
    MOD_ALT,
    MOD_CONTROL,
    MOD_NOREPEAT,
    WM_HOTKEY,
    logger,
)


class _WIN_MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint),
        ("pt_x", ctypes.c_long),
        ("pt_y", ctypes.c_long),
    ]


_WIN_MSG_PTR = ctypes.POINTER(_WIN_MSG)


class HotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self, callbacks: dict[int, callable]) -> None:
        super().__init__()
        self.callbacks = callbacks
        self._registered: list[int] = []
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            mods = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
            bindings = (
                (HK_TOGGLE, ord("S")),
                (HK_LOCK, ord("L")),
                (HK_VISIBLE, ord("H")),
                (HK_COPY, ord("C")),
                (HK_REPLAY, ord("K")),
                (HK_RECAP, ord("R")),
            )
            for hid, vk in bindings:
                if user32.RegisterHotKey(None, hid, mods, vk):
                    self._registered.append(hid)
                else:
                    logger.warning("Could not register hotkey id=%d", hid)

    def unregister(self) -> None:
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            for hid in self._registered:
                user32.UnregisterHotKey(None, hid)
            self._registered.clear()

    def nativeEventFilter(self, event_type, message):
        if sys.platform == "win32" and event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            msg = ctypes.cast(int(message), _WIN_MSG_PTR).contents
            if msg.message == WM_HOTKEY and msg.wParam in self.callbacks:
                self.callbacks[msg.wParam]()
                return True, 0
        return False, 0
