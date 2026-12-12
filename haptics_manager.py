# haptics_manager.py

import time

THRESHOLD_BASS_RUMBLE = 0.397
THRESHOLD_SNARE_RUMBLE = 0.397
THRESHOLD_HIHAT_RUMBLE = 0.397

#______________________________________________________________________________________________________
#___HAPTICS/VIBROTACTILE_HF8-SEAT______

import re
import serial
import serial.tools.list_ports

class HF8SerialRumble:
    """
    Direct USB-Serial driver for the Next Level Racing HF8.
    Supports:
      - HF8SerialRumble()                 -> Auto-detect via USB scan + 'P\\r' handshake
      - HF8SerialRumble(port="COM4")      -> Open specific COM port directly
      - HF8SerialRumble(vid=0x..., pid=0x...) -> Filter strictly to a specific USB chip
    Protocol: 115200 baud, ASCII commands 'M<0-7><0-255>\\r'.
    """
    # Map your 3 frequency bands onto the 8 physical motors
    BAND_MOTORS = {
        "bass":  (0, 1, 2, 3),  # Thighs + Buttocks
        "snare": (4, 5),        # Mid/Lower Back
        "hihat": (6, 7),        # Shoulders / Upper Back

#       "bass":  (2, 3),  # TESTING buttock_boost
    }

    def __init__(self, port="AUTO", vid=None, pid=None):
        self.ser = None
        self.port = None
        self._connected = False

        self.forces = {"bass": 0.0, "snare": 0.0, "hihat": 0.0}
        self.end_times = {"bass": 0.0, "snare": 0.0, "hihat": 0.0}
        self.last_motor_vals = [-1] * 8  # Cache to avoid resending unchanged values

        if port and isinstance(port, str) and port.upper() != "AUTO" and vid is None and pid is None:
            self._connect_direct(port)
        else:
            self._auto_detect(vid=vid, pid=pid)

    def is_connected(self) -> bool:
        return bool(self._connected and self.ser is not None and self.ser.is_open)

    def _open_port(self, port_name, timeout=0.15):
        """
        Opens a COM port with 1.5 stopbits (falling back to 1 stopbit if driver rejects 1.5).
        """
        for stopbits in (serial.STOPBITS_ONE_POINT_FIVE, serial.STOPBITS_ONE):
            try:
                return serial.Serial(
                    port=port_name,
                    baudrate=115200,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=stopbits,
                    timeout=timeout,
                    write_timeout=0.05,
                )
            except serial.SerialException:
                continue
        return None

    def _probe_hf8(self, ser):
        """
        Sends 'P\\r' and returns the status string if it matches 'E<num>,A<0|1>'.
        """
        try:
            ser.reset_input_buffer()
            ser.write(b"P\r")
            resp = ser.read_until(b"\r").decode("ascii", errors="ignore").strip()
            if re.fullmatch(r"E\d+,\s*A[01]", resp):
                return resp
        except serial.SerialException:
            pass
        return None

    def _connect_direct(self, port_name):
        ser = self._open_port(port_name)
        if ser is None:
            print(f"HF8: Could not open {port_name}.")
            return

        status = self._probe_hf8(ser)
        self.ser = ser
        self.port = port_name
        self._connected = True
        print(f"HF8 connected on {port_name} | Status: {status or 'No reply (check power/mode)'}")
        if status and ",A1" in status:
            print("WARNING: HF8 is in 3.5mm Audio Mode! Short/hold button for USB Mode.")

    def _auto_detect(self, vid=None, pid=None):
        candidates = []
        for p in serial.tools.list_ports.comports():
            hwid = (p.hwid or "").upper()
            # Skip legacy motherboard ports & Bluetooth virtual COM ports (which hang on open)
            if "USB" not in hwid or "BTHENUM" in hwid:
                continue
            if vid is not None and p.vid != vid:
                continue
            if pid is not None and p.pid != pid:
                continue
            candidates.append(p)

        for p in candidates:
            ser = self._open_port(p.device, timeout=0.15)
            if ser is None:
                continue  # Port busy (e.g. used by SimHub/HFS) or inaccessible

            status = self._probe_hf8(ser)
            if status:
                self.ser = ser
                self.port = p.device
                self._connected = True
                print(f"HF8 auto-detected on {p.device} ({p.description}) | Status: {status}")
                if ",A1" in status:
                    print("WARNING: HF8 is in 3.5mm Audio Mode! Switch to USB Mode.")
                return
            else:
                ser.close()

        print("HF8 not detected (check 12V power brick & USB cable). Continuing without HF8.")

    def _apply_hardware(self):
        if not self.is_connected():
            return

        buttock_boost = 1.5  # e.g., +50% intensity for motors 2 & 3

        commands = []
        for band, motors in self.BAND_MOTORS.items():
            base_intensity = self.forces[band] * 255
            for m in motors:
                if m in (2, 3):
                    intensity = int(round(base_intensity * buttock_boost))
                else:
                    intensity = int(round(base_intensity))

                # Clamp to valid 0–255 hardware range
                intensity = max(0, min(255, intensity))

                if self.last_motor_vals[m] != intensity:
                    commands.append(f"M{m}{intensity}\r")
                    self.last_motor_vals[m] = intensity

        if commands:
            try:
                self.ser.write("".join(commands).encode("ascii"))
            except serial.SerialException:
                print("HF8 disconnected!")
                self._connected = False
                self.last_motor_vals = [-1] * 8
                try:
                    self.ser.close()
                except serial.SerialException:
                    pass
                self.ser = None

    def trigger(self, band, force, duration):
        if force <= 0.0 or duration <= 0.0:
            return
        self.forces[band] = max(0.0, min(1.0, force))
        self.end_times[band] = time.time() + duration

    def update(self, bass_sync=(0.0, 0.0), snare_sync=(0.0, 0.0), hihat_sync=(0.0, 0.0)):
        now = time.time()

        for band in ("bass", "snare", "hihat"):
            if self.forces[band] > 0.0 and now >= self.end_times[band]:
                self.forces[band] = 0.0

        self.trigger("bass",  *bass_sync)
        self.trigger("snare", *snare_sync)
        self.trigger("hihat", *hihat_sync)

        self._apply_hardware()

    def stop(self):
        """
        Zeros all motors without closing the COM port (good between playlist songs).
        """
        self.forces = {"bass": 0.0, "snare": 0.0, "hihat": 0.0}
        self.end_times = {"bass": 0.0, "snare": 0.0, "hihat": 0.0}
        self._apply_hardware()

    def close(self):
        """
        Zeros motors and releases the COM port back to Windows.
        """
        self.stop()
        if self.ser and self.ser.is_open:
            try:
                self.ser.close()
            except serial.SerialException:
                pass
        self.ser = None
        self._connected = False
        self.last_motor_vals = [-1] * 8

#______________________________________________________________________________________________________
#___HAPTICS/VIBROTACTILE_XBOX-CONTROLLER___

import ctypes

# --- WINDOWS API C-STRUCTS FOR XBOX RUMBLE ---
class XINPUT_VIBRATION(ctypes.Structure):
    _fields_ = [("wLeftMotorSpeed", ctypes.c_ushort),
                ("wRightMotorSpeed", ctypes.c_ushort)]

# Load the Windows XInput DLL
try:
    xinput = ctypes.windll.xinput1_4  # Windows 8, 10, 11
except OSError:
    xinput = ctypes.windll.xinput1_3  # Windows 7

class XboxControllerRumble:
    def __init__(self, controller_id=0):
        self.controller_id = controller_id
        
        # Track timers and current forces independently!
        self.left_end_time = 0.0
        self.right_end_time = 0.0
        self.current_left = 0.0
        self.current_right = 0.0
        self._connected = self.check_connection()

    def is_connected(self) -> bool:
        return self._connected

    def check_connection(self):
        """
        Tests if the controller is plugged in by sending a dummy command.
        """
        vibration = XINPUT_VIBRATION(0, 0)
        result = xinput.XInputSetState(self.controller_id, ctypes.byref(vibration))
        
        # 0 means ERROR_SUCCESS. Anything else means disconnected.
        return result == 0

    def _apply_hardware(self):
        """
        Internal function that sends both current states to the controller.
        """

        if not self._connected:
            return

        vibration = XINPUT_VIBRATION()
        vibration.wLeftMotorSpeed = int(self.current_left * 65535)
        vibration.wRightMotorSpeed = int(self.current_right * 65535)

        result = xinput.XInputSetState(self.controller_id, ctypes.byref(vibration))
        
        # If the controller gets unplugged mid-game, update our tracker
        if result != 0 and self._connected:
            print("Controller disconnected!")
            self._connected = False
            
        # If the controller gets plugged back in mid-game, update our tracker
        elif result == 0 and not self._connected:
            print("Controller connected!")
            self._connected = True

    def rumble_left(self, force, duration):
        """
        Turns on the Left motor WITHOUT affecting the Right motor.
        """
        self.current_left = max(0.0, min(1.0, force))
        self.left_end_time = time.time() + duration
        self._apply_hardware()

    def rumble_right(self, force, duration):
        """
        Turns on the Right motor WITHOUT affecting the Left motor.
        """
        self.current_right = max(0.0, min(1.0, force))
        self.right_end_time = time.time() + duration
        self._apply_hardware()

    def update(self):
        """
        Checks timers independently and turns off motors only if their specific time is up.
        """
        now = time.time()
        changed = False
        
        # Check left motor
        if self.current_left > 0.0 and now >= self.left_end_time:
            self.current_left = 0.0
            changed = True
            
        # Check right motor
        if self.current_right > 0.0 and now >= self.right_end_time:
            self.current_right = 0.0
            changed = True
            
        # Only talk to the controller hardware if something actually finished
        if changed:
            self._apply_hardware()
            
    def stop(self):
        self.current_left = 0.0
        self.current_right = 0.0
        self._apply_hardware()

def Get_Rumble_Sync(anim_data_1, anim_data_2, anim_data_3, 
                    anim_data_index_1, anim_data_index_2, anim_data_index_3,
                    anim_max_index_1, anim_max_index_2, anim_max_index_3,
                    prev_amplitude_bass, prev_amplitude_snare,
                    audio_time_elapsed_rumble):

    apply_rumble_1 = apply_rumble_2 = apply_rumble_3 = False

    #______________________________________________________________________________________________________
    #___AUDIO_SYNC_________
    # Determine the rumble effect ONCE for the entire frame

    #______________________
    # Create a temporary variable to hold the highest spike we find this frame
    highest_bass_this_frame  = 0.0
    highest_snare_this_frame = 0.0
    highest_hihat_this_frame = 0.0

    # Fast-forward our CSV data index to match the song's current time
    # This ensures the visuals stay perfectly in sync even if the frame rate drops
    #___BASS_______________
    while anim_data_index_1 < anim_max_index_1 and anim_data_1[anim_data_index_1 + 1][0] < audio_time_elapsed_rumble:
        anim_data_index_1 += 1
        # Check if this skipped frame had a high amplitude
        if anim_data_1[anim_data_index_1][1] > highest_bass_this_frame:
            highest_bass_this_frame = anim_data_1[anim_data_index_1][1]
    current_amplitude_bass = highest_bass_this_frame

    if current_amplitude_bass >= THRESHOLD_BASS_RUMBLE:
        bass_amplitude_delta = round(current_amplitude_bass - prev_amplitude_bass, 4)
        prev_amplitude_bass = current_amplitude_bass
    else:
        bass_amplitude_delta = 0

    #___SNARE______________
    while anim_data_index_2 < anim_max_index_2 and anim_data_2[anim_data_index_2 + 1][0] < audio_time_elapsed_rumble:
        anim_data_index_2 += 1
        if anim_data_2[anim_data_index_2][1] > highest_snare_this_frame:
            highest_snare_this_frame = anim_data_2[anim_data_index_2][1]
    current_amplitude_snare = highest_snare_this_frame

    if current_amplitude_snare >= THRESHOLD_SNARE_RUMBLE:
        snare_amplitude_delta = round(current_amplitude_snare - prev_amplitude_snare, 4)
        prev_amplitude_snare = current_amplitude_snare
    else:
        snare_amplitude_delta = 0

    #___HIHAT______________
    while anim_data_index_3 < anim_max_index_3 and anim_data_3[anim_data_index_3 + 1][0] < audio_time_elapsed_rumble:
        anim_data_index_3 += 1
        if anim_data_3[anim_data_index_3][1] > highest_hihat_this_frame:
            highest_hihat_this_frame = anim_data_3[anim_data_index_3][1]
    current_amplitude_hihat = highest_hihat_this_frame

    bass_snare_delta = abs(bass_amplitude_delta - snare_amplitude_delta)

    if current_amplitude_bass >= THRESHOLD_BASS_RUMBLE:
        apply_rumble_1 = True

    if current_amplitude_snare >= THRESHOLD_SNARE_RUMBLE: # and bass_snare_delta >= 0.05:
        apply_rumble_2 = True

    if current_amplitude_hihat >= THRESHOLD_HIHAT_RUMBLE:
        apply_rumble_3 = True

    # 1. Initialize variables for this specific frame
    target_left_force = 0.0
    target_left_duration = 0.0
    target_right_force = 0.0
    target_right_duration = 0.0

    # --- BASS (Left Motor) ---
    if apply_rumble_1:
        if current_amplitude_bass > 0.5:
            target_left_duration = 0.08
            target_left_force = 1.0
        elif current_amplitude_bass > 0.1:
            target_left_duration = 0.05
            target_left_force = 0.2 + current_amplitude_bass

    target_hf8_bass = (target_left_force, target_left_duration)

    # --- SNARE (Right Motor) ---
    if apply_rumble_2:
        if current_amplitude_snare > 0.6:
            target_right_duration = 0.08
            target_right_force = 1.0
        elif current_amplitude_snare > 0.1:
            target_right_duration = 0.05
            target_right_force = 0.2 + current_amplitude_snare

    target_hf8_snare = (target_right_force, target_right_duration)

    # --- HI-HAT (Right Motor) ---
    target_hf8_hihat = (0.0, 0.0)
    if apply_rumble_3:
        temp_force = 0.0
        temp_duration = 0.0
    
        if current_amplitude_hihat > 0.6:
            temp_duration = 0.08
            temp_force = 1.0
        elif current_amplitude_hihat > 0.1:
            temp_duration = 0.05
            temp_force = 0.2 + current_amplitude_hihat

        target_hf8_hihat = (temp_force, temp_duration)
        
        # We use the higher value to ensure a weak hi-hat doesn't overwrite a heavy snare!
        if temp_force > target_right_force:
            target_right_force = temp_force
            target_right_duration = temp_duration

    return target_hf8_bass, target_hf8_snare, target_hf8_hihat, \
           (target_left_force, target_left_duration), \
           (target_right_force, target_right_duration), \
           prev_amplitude_bass, prev_amplitude_snare, \
           anim_data_index_1, anim_data_index_2, anim_data_index_3
