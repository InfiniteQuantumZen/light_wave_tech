# xbox_vr_controls.py

import ctypes
import ctypes.wintypes
import time

class _XINPUT_GAMEPAD(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.c_ushort),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    ]

class _XINPUT_STATE(ctypes.Structure):
    _fields_ = [
        ("dwPacketNumber", ctypes.wintypes.DWORD),
        ("Gamepad", _XINPUT_GAMEPAD),
    ]

class XboxController:
    BUTTONS = {
        "DPAD_UP": 0x0001,
        "DPAD_DOWN": 0x0002,
        "DPAD_LEFT": 0x0004,
        "DPAD_RIGHT": 0x0008,
        "START": 0x0010,
        "BACK": 0x0020,
        "L3": 0x0040,
        "R3": 0x0080,
        "LB": 0x0100,
        "RB": 0x0200,
        "A": 0x1000,
        "B": 0x2000,
        "X": 0x4000,
        "Y": 0x8000,
    }

    def __init__(self, stick_deadzone=0.20, trigger_deadzone=0.12, controller_id=None):
        self.stick_dz = stick_deadzone
        self.trigger_dz = trigger_deadzone
        self._fixed_slot = None if controller_id is None else int(controller_id)
        self._xinput = None
        for dll in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
            try:
                lib = ctypes.WinDLL(dll)
                lib.XInputGetState.argtypes = [ctypes.wintypes.DWORD, ctypes.POINTER(_XINPUT_STATE)]
                lib.XInputGetState.restype = ctypes.wintypes.DWORD
                self._xinput = lib
                break
            except OSError:
                continue

        self._slot = 0 if self._fixed_slot is None else self._fixed_slot
        self._last_scan = 0.0
        self.connected = False
        self._buttons = 0
        self._prev_buttons = 0
        self.lx = self.ly = self.rx = self.ry = 0.0
        self.lt = self.rt = 0.0

    def _norm_stick(self, raw):
        v = max(-1.0, raw / 32767.0)
        if abs(v) < self.stick_dz:
            return 0.0
        sign = 1.0 if v > 0.0 else -1.0
        return sign * (abs(v) - self.stick_dz) / (1.0 - self.stick_dz)

    def _norm_trigger(self, raw):
        v = raw / 255.0
        if v < self.trigger_dz:
            return 0.0
        return (v - self.trigger_dz) / (1.0 - self.trigger_dz)

    def update(self):
        """Call once per frame. Safely becomes a no-op if no controller is connected."""
        self._prev_buttons = self._buttons
        if self._xinput is None:
            return

        if self._fixed_slot is not None and not self.connected:
            now = time.perf_counter()
            if (now - self._last_scan) < 0.5:
                return
            self._last_scan = now

        state = _XINPUT_STATE()
        res = self._xinput.XInputGetState(self._slot, ctypes.byref(state))

        if res != 0 and self._fixed_slot is None:
            now = time.perf_counter()
            if now - self._last_scan > 0.5:
                self._last_scan = now
                for idx in range(4):
                    if self._xinput.XInputGetState(idx, ctypes.byref(state)) == 0:
                        self._slot = idx
                        res = 0
                        break

        if res != 0:
            self.connected = False
            self._buttons = 0
            self.lx = self.ly = self.rx = self.ry = self.lt = self.rt = 0.0
            return

        self.connected = True
        gp = state.Gamepad
        self._buttons = gp.wButtons
        self.lx = self._norm_stick(gp.sThumbLX)
        self.ly = self._norm_stick(gp.sThumbLY)
        self.rx = self._norm_stick(gp.sThumbRX)
        self.ry = self._norm_stick(gp.sThumbRY)
        self.lt = self._norm_trigger(gp.bLeftTrigger)
        self.rt = self._norm_trigger(gp.bRightTrigger)

    def held(self, name):
        mask = self.BUTTONS[name]
        return bool(self._buttons & mask)

    def pressed(self, name):
        """True only on the single frame the button goes down."""
        mask = self.BUTTONS[name]
        return bool((self._buttons & mask) and not (self._prev_buttons & mask))