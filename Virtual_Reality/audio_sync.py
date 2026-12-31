# audio_sync.py

import http.client
import json
import math
import socket
import threading
import time


class AudioSyncClient:
    """Non-blocking SSE client for v5_32-bit_pygame_mini_audio_player.py."""

    def __init__(self, host="127.0.0.1", port=8765, path="/audio-stream"):
        self.host = host
        self.port = int(port)
        self.path = path

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._conn = None

        self._raw_kick = 0.0
        self._raw_snare = 0.0
        self._raw_hihat = 0.0
        self._last_packet_t = 0.0
        self.connected = False

        # Smoothed envelopes owned by the render thread
        self.kick = 0.0
        self.snare = 0.0
        self.hihat = 0.0

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop_event.is_set():
            conn = None
            resp = None
            try:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=2.0)
                self._conn = conn
                conn.connect()
                if conn.sock is not None:
                    try:
                        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except OSError:
                        pass

                conn.putrequest("GET", self.path)
                conn.putheader("Accept", "text/event-stream")
                conn.endheaders()

                resp = conn.getresponse()
                if resp.status != 200:
                    raise OSError(f"Unexpected HTTP {resp.status}")

                self.connected = True
                while not self._stop_event.is_set():
                    line = resp.readline()
                    if not line:
                        break
                    if not line.startswith(b"data:"):
                        continue

                    try:
                        data = json.loads(line[5:].strip())
                    except ValueError:
                        continue

                    if data.get("direct"):
                        k = float(data.get("direct_kick", 0.0))
                        s = float(data.get("direct_snare", 0.0))
                        h = float(data.get("direct_hihat", 0.0))
                    else:
                        k = max(float(data.get("kick_sub", 0.0)), float(data.get("kick_punch", 0.0)))
                        s = float(data.get("snare", 0.0))
                        h = float(data.get("hihat", 0.0))

                    now = time.perf_counter()
                    with self._lock:
                        self._raw_kick = max(0.0, min(1.0, k))
                        self._raw_snare = max(0.0, min(1.0, s))
                        self._raw_hihat = max(0.0, min(1.0, h))
                        self._last_packet_t = now
            except (OSError, http.client.HTTPException):
                pass
            finally:
                self.connected = False
                if resp is not None:
                    try:
                        resp.close()
                    except OSError:
                        pass
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
                self._conn = None

            if not self._stop_event.is_set():
                self._stop_event.wait(timeout=1.0)

    def sample(self, dt):
        """Instant attack on beats, smooth exponential decay between SSE updates."""
        now = time.perf_counter()
        with self._lock:
            stale = (now - self._last_packet_t) > 0.35
            rk = 0.0 if stale else self._raw_kick
            rs = 0.0 if stale else self._raw_snare
            rh = 0.0 if stale else self._raw_hihat

        # Matches VisualPulseEnvelope decay rates in the audio player
        self.kick = max(rk, self.kick * math.exp(-dt * 11.5))
        self.snare = max(rs, self.snare * math.exp(-dt * 15.0))
        self.hihat = max(rh, self.hihat * math.exp(-dt * 22.0))
        return self.kick, self.snare, self.hihat

    def reset_smooth(self):
        self.kick = self.snare = self.hihat = 0.0

    def stop(self):
        self._stop_event.set()
        conn = self._conn
        if conn is not None:
            try:
                if conn.sock is not None:
                    conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        self._thread.join(timeout=1.5)


import numpy as np
from dataclasses import dataclass


@dataclass
class _GatedBandState:
    base_delta: float
    cooldown_s: float
    peak_init: float
    peak: float = 0.0
    ref: float = 0.0
    hit_peak: float = 0.0
    armed: bool = True
    last_hit_s: float = -1.0

    def __post_init__(self):
        self.peak = self.peak_init


def _import_pyaudiowpatch():
    try:
        import pyaudiowpatch as pyaudio
        return pyaudio
    except ImportError:
        return None


def list_wasapi_loopback_devices():
    """Print available Windows WASAPI loopback endpoints (speakers, headphones, VR HMD)."""
    pyaudio = _import_pyaudiowpatch()
    if pyaudio is None:
        print("PyAudioWPatch is not installed. Run: pip install PyAudioWPatch")
        return

    with pyaudio.PyAudio() as p:
        default_idx = None
        try:
            default_idx = p.get_default_wasapi_loopback()["index"]
        except Exception:
            pass

        print("WASAPI Loopback Devices:")
        for dev in p.get_loopback_device_info_generator():
            mark = " [DEFAULT]" if dev["index"] == default_idx else ""
            print(
                f"  [{dev['index']}] {dev['name']} "
                f"({int(dev['maxInputChannels'])}ch, {int(dev['defaultSampleRate'])} Hz){mark}"
            )


def _select_loopback_device(pa, selector):
    if selector is None:
        return pa.get_default_wasapi_loopback()

    sel_str = str(selector).strip()
    if sel_str.isdigit():
        idx = int(sel_str)
        info = pa.get_device_info_by_index(idx)
        if not info.get("isLoopbackDevice", False):
            # If the user gave an output device index, resolve its loopback mirror
            return pa.get_wasapi_loopback_analogue_by_index(idx)
        return info

    needle = sel_str.lower()
    for dev in pa.get_loopback_device_info_generator():
        if needle in dev.get("name", "").lower():
            return dev
    raise LookupError(f"No WASAPI loopback device matching '{sel_str}'")


class SystemAudioSyncClient:
    """
    Windows WASAPI loopback audio sync mirroring the HTML file's Web Audio AnalyserNode
    + gated transient detector, with pre-FFT AGC so low-volume endpoints (e.g. PSVR2 at
    5-20% Windows volume) respond identically to full-scale line audio.
    """

    FFT_SIZE = 2048
    NUM_BINS = 1024
    MIN_DB = -85.0
    MAX_DB = -3.0
    SMOOTHING = 0.15

    def __init__(
        self,
        device=None,
        gate_threshold=0.96,
        sensitivity=3.00,
        analysis_fps=72.0,
        peak_init=None,
        frames_per_buffer=512,
        input_gain=1.0,
        agc_enabled=True,
        max_gain=64.0,
        target_peak=0.85,
        silence_peak=0.0008,
        peak_floor=0.05,
        debug=False,
    ):
        self.device_selector = device
        self.gate_threshold = max(0.10, min(1.05, float(gate_threshold)))
        self.sensitivity = max(0.0, min(3.0, float(sensitivity)))
        self.analysis_fps = max(20.0, min(240.0, float(analysis_fps)))
        self.frames_per_buffer = int(frames_per_buffer)
        self._peak_init_override = None if peak_init is None else max(0.05, float(peak_init))

        self.input_gain = max(0.01, float(input_gain))
        self.agc_enabled = bool(agc_enabled)
        self.max_gain = max(1.0, float(max_gain))
        self.target_peak = max(0.1, min(1.0, float(target_peak)))
        self.silence_peak = max(0.0, float(silence_peak))
        self.peak_floor = max(0.01, float(peak_floor))
        self.debug = bool(debug)

        self._min_agc_peak = self.target_peak / self.max_gain
        self._agc_peak = max(self._min_agc_peak, 0.05)
        self._last_debug_t = 0.0
        self._dbg_hits = [0, 0, 0]
        self._dev_name = ""

        # Periodic Blackman window matching W3C Web Audio AnalyserNode (alpha = 0.16)
        n = np.arange(self.FFT_SIZE, dtype=np.float32)
        alpha = 0.16
        a0, a1, a2 = 0.5 * (1.0 - alpha), 0.5, 0.5 * alpha
        self._window = (
            a0
            - a1 * np.cos(2.0 * np.pi * n / self.FFT_SIZE)
            + a2 * np.cos(4.0 * np.pi * n / self.FFT_SIZE)
        ).astype(np.float32)

        self._ring_lock = threading.Lock()
        self._ring = np.zeros(self.FFT_SIZE, dtype=np.float32)
        self._write_pos = 0
        self._last_callback_t = 0.0
        self._sample_rate = 48000.0
        self._channels = 2

        self._lock = threading.Lock()
        self._pending_kick = 0.0
        self._pending_snare = 0.0
        self._pending_hihat = 0.0

        self._stop_event = threading.Event()
        self.connected = False

        # Smoothed envelopes owned by the render thread
        self.kick = 0.0
        self.snare = 0.0
        self.hihat = 0.0

        self._init_gate_state()

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _init_gate_state(self):
        p_b = self._peak_init_override if self._peak_init_override is not None else 0.35
        p_s = self._peak_init_override if self._peak_init_override is not None else 0.30
        p_h = self._peak_init_override if self._peak_init_override is not None else 0.25
        self._bass = _GatedBandState(base_delta=0.10, cooldown_s=0.110, peak_init=p_b)
        self._snare = _GatedBandState(base_delta=0.12, cooldown_s=0.095, peak_init=p_s)
        self._hihat = _GatedBandState(base_delta=0.13, cooldown_s=0.065, peak_init=p_h)
        self._prev_mag = np.zeros(self.NUM_BINS, dtype=np.float32)

    def _on_audio(self, in_data, _frame_count, _time_info, _status_flags):
        pyaudio = self._pa_mod
        if self._stop_event.is_set():
            return (None, pyaudio.paComplete)
        if not in_data:
            return (None, pyaudio.paContinue)

        raw = np.frombuffer(in_data, dtype=np.float32)
        ch = self._channels
        if ch > 1:
            n_frames = raw.size // ch
            if n_frames <= 0:
                return (None, pyaudio.paContinue)
            mono = raw[: n_frames * ch].reshape(n_frames, ch).mean(axis=1)
        else:
            mono = raw

        n = mono.size
        if n > 0:
            buf_len = self.FFT_SIZE
            with self._ring_lock:
                if n >= buf_len:
                    np.copyto(self._ring, mono[-buf_len:])
                    self._write_pos = 0
                else:
                    wp = self._write_pos
                    first = min(n, buf_len - wp)
                    self._ring[wp : wp + first] = mono[:first]
                    rem = n - first
                    if rem > 0:
                        self._ring[:rem] = mono[first:]
                    self._write_pos = (wp + n) % buf_len
                self._last_callback_t = time.perf_counter()

        return (None, pyaudio.paContinue)

    @staticmethod
    def _band_power(bins, sample_rate, hz_min, hz_max, gamma=1.0):
        bin_hz = (sample_rate * 0.5) / bins.shape[0]
        i0 = max(0, int(math.floor(hz_min / bin_hz)))
        i1 = min(bins.shape[0] - 1, int(math.ceil(hz_max / bin_hz)))
        sl = bins[i0 : i1 + 1]
        if gamma != 1.0:
            sl = np.power(sl, gamma)
        return float(sl.mean()) * 0.40 + float(sl.max()) * 0.60

    def _eval_gated_band(self, band: _GatedBandState, curr, th, dt, now, sens_scale):
        prev_ref = band.ref
        delta = curr - prev_ref
        if curr < prev_ref:
            band.ref = max(curr, prev_ref * math.exp(-dt * 14.0))
        else:
            up = math.exp(-dt * 6.0)
            band.ref = prev_ref * up + curr * (1.0 - up)

        if not band.armed:
            if curr > band.hit_peak:
                band.hit_peak = curr
            if curr < th * 0.92 or curr < band.hit_peak * 0.78:
                band.armed = True

        min_delta = band.base_delta / sens_scale
        cooldown_ok = (now - band.last_hit_s) >= band.cooldown_s
        strong_override = delta >= min_delta * 2.5

        if curr >= th and cooldown_ok and ((band.armed and delta >= min_delta) or strong_override):
            band.last_hit_s = now
            band.ref = curr
            band.hit_peak = curr
            band.armed = False

            over = max(0.0, min(1.0, (curr - th) / max(0.05, 1.0 - th)))
            edge = max(0.0, min(1.0, delta / max(0.05, min_delta * 3.0)))
            return min(1.0, 0.22 + 0.50 * math.sqrt(over) + 0.28 * edge)
        return 0.0

    def _analyze_frame(self, samples, sr, dt, now):
        raw_peak = float(np.max(np.abs(samples)))
        agc_gain = 1.0

        if self.agc_enabled:
            if raw_peak < self.silence_peak:
                # Below digital noise floor: feed silence without ramping AGC gain up
                scaled = np.zeros_like(samples)
                agc_gain = min(self.max_gain, self.target_peak / self._agc_peak)
            else:
                agc_decay = math.exp(-dt * 0.15)  # ~4.6s half-life keeps kick contrast intact
                self._agc_peak = max(self._min_agc_peak, raw_peak, self._agc_peak * agc_decay)
                agc_gain = min(self.max_gain, self.target_peak / self._agc_peak)
                scaled = samples * (agc_gain * self.input_gain)
        else:
            scaled = samples * self.input_gain

        windowed = scaled * self._window
        mag = np.abs(np.fft.rfft(windowed))[: self.NUM_BINS].astype(np.float32) / float(self.FFT_SIZE)

        smooth_alpha = self.SMOOTHING ** (dt * 72.0) if self.SMOOTHING > 0.0 else 0.0
        self._prev_mag *= smooth_alpha
        self._prev_mag += (1.0 - smooth_alpha) * mag

        db = 20.0 * np.log10(np.maximum(self._prev_mag, 1e-12))
        bins = np.clip((db - self.MIN_DB) / (self.MAX_DB - self.MIN_DB), 0.0, 1.0)

        kick_sub = self._band_power(bins, sr, 36.0, 92.0, 2.4)
        kick_punch = self._band_power(bins, sr, 92.0, 165.0, 2.4)
        raw_bass = max(kick_sub, kick_punch) * 0.75 + ((kick_sub + kick_punch) * 0.5) * 0.25
        raw_snare = (
            self._band_power(bins, sr, 180.0, 360.0, 1.2) * 0.42
            + self._band_power(bins, sr, 1600.0, 3800.0, 1.2) * 0.58
        )
        raw_hihat = self._band_power(bins, sr, 6000.0, 14500.0, 1.1)

        peak_decay = math.exp(-dt * 0.02)
        self._bass.peak = max(self.peak_floor, raw_bass, self._bass.peak * peak_decay)
        self._snare.peak = max(self.peak_floor, raw_snare, self._snare.peak * peak_decay)
        self._hihat.peak = max(self.peak_floor, raw_hihat, self._hihat.peak * peak_decay)

        curr_bass = min(1.0, raw_bass / self._bass.peak)
        curr_snare = min(1.0, raw_snare / self._snare.peak)
        curr_hihat = min(1.0, raw_hihat / self._hihat.peak)

        th = self.gate_threshold
        sens_scale = max(0.55, min(2.0, self.sensitivity / 1.30))

        hb = self._eval_gated_band(self._bass, curr_bass, th, dt, now, sens_scale)
        hs = self._eval_gated_band(self._snare, curr_snare, th, dt, now, sens_scale)
        hh = self._eval_gated_band(self._hihat, curr_hihat, th, dt, now, sens_scale)

        if hb > 0.0:
            self._dbg_hits[0] += 1
        if hs > 0.0:
            self._dbg_hits[1] += 1
        if hh > 0.0:
            self._dbg_hits[2] += 1

        if hb > 0.0 or hs > 0.0 or hh > 0.0:
            with self._lock:
                if hb > self._pending_kick:
                    self._pending_kick = hb
                if hs > self._pending_snare:
                    self._pending_snare = hs
                if hh > self._pending_hihat:
                    self._pending_hihat = hh

        if self.debug and (now - self._last_debug_t) >= 0.5:
            self._last_debug_t = now
            print(
                f"[Audio] peak={raw_peak:.4f} gain={agc_gain * self.input_gain:4.1f}x | "
                f"B={raw_bass:.2f}/{self._bass.peak:.2f}({curr_bass:.2f}) "
                f"S={raw_snare:.2f}/{self._snare.peak:.2f}({curr_snare:.2f}) "
                f"H={raw_hihat:.2f}/{self._hihat.peak:.2f}({curr_hihat:.2f}) | "
                f"hits K={self._dbg_hits[0]} S={self._dbg_hits[1]} H={self._dbg_hits[2]}"
            )
            self._dbg_hits = [0, 0, 0]

    def _run(self):
        pyaudio = _import_pyaudiowpatch()
        if pyaudio is None:
            print("[SystemAudio] PyAudioWPatch missing. Install with: pip install PyAudioWPatch")
            return
        self._pa_mod = pyaudio

        hop_s = 1.0 / self.analysis_fps
        work = np.zeros(self.FFT_SIZE, dtype=np.float32)
        zeros = np.zeros(self.FFT_SIZE, dtype=np.float32)

        while not self._stop_event.is_set():
            pa = None
            stream = None
            try:
                pa = pyaudio.PyAudio()
                dev = _select_loopback_device(pa, self.device_selector)
                self._dev_name = dev.get("name", "")
                self._channels = max(1, int(dev["maxInputChannels"]))
                self._sample_rate = float(dev["defaultSampleRate"])

                with self._ring_lock:
                    self._ring.fill(0.0)
                    self._write_pos = 0
                    self._last_callback_t = 0.0

                stream = pa.open(
                    format=pyaudio.paFloat32,
                    channels=self._channels,
                    rate=int(self._sample_rate),
                    input=True,
                    input_device_index=dev["index"],
                    frames_per_buffer=self.frames_per_buffer,
                    stream_callback=self._on_audio,
                )
                stream.start_stream()
                self.connected = True
                print(
                    f"[SystemAudio] WASAPI loopback active: {self._dev_name} "
                    f"({self._channels}ch, {int(self._sample_rate)} Hz, "
                    f"gate={self.gate_threshold:.2f}, sens={self.sensitivity:.2f}, "
                    f"agc={'ON' if self.agc_enabled else 'OFF'}, gain={self.input_gain:.2f})"
                )

                prev_t = time.perf_counter()
                next_tick = prev_t + hop_s

                while not self._stop_event.is_set():
                    if not stream.is_active():
                        raise RuntimeError("WASAPI loopback stream stopped unexpectedly")

                    now = time.perf_counter()
                    sleep_s = next_tick - now
                    if sleep_s > 0.0:
                        if self._stop_event.wait(timeout=sleep_s):
                            break
                        now = time.perf_counter()

                    dt = max(0.001, min(0.05, now - prev_t))
                    prev_t = now
                    next_tick = now + hop_s if (now - next_tick) > hop_s else next_tick + hop_s

                    with self._ring_lock:
                        silent = (now - self._last_callback_t) > 0.12
                        if not silent:
                            wp = self._write_pos
                            if wp == 0:
                                np.copyto(work, self._ring)
                            else:
                                tail = self.FFT_SIZE - wp
                                work[:tail] = self._ring[wp:]
                                work[tail:] = self._ring[:wp]

                    self._analyze_frame(zeros if silent else work, self._sample_rate, dt, now)

            except Exception as e:
                print(f"[SystemAudio] Loopback error ({e}); retrying in 1.5s...")
            finally:
                self.connected = False
                if stream is not None:
                    try:
                        stream.stop_stream()
                    except Exception:
                        pass
                    try:
                        stream.close()
                    except Exception:
                        pass
                if pa is not None:
                    try:
                        pa.terminate()
                    except Exception:
                        pass

            if not self._stop_event.is_set():
                self._stop_event.wait(timeout=1.5)

    def sample(self, dt):
        with self._lock:
            pk = self._pending_kick
            ps = self._pending_snare
            ph = self._pending_hihat
            self._pending_kick = 0.0
            self._pending_snare = 0.0
            self._pending_hihat = 0.0

        self.kick = max(pk, self.kick * math.exp(-dt * 13.0))
        self.snare = max(ps, self.snare * math.exp(-dt * 20.0))
        self.hihat = max(ph, self.hihat * math.exp(-dt * 20.0))
        return self.kick, self.snare, self.hihat

    def reset_smooth(self):
        with self._lock:
            self._pending_kick = 0.0
            self._pending_snare = 0.0
            self._pending_hihat = 0.0
        self.kick = 0.0
        self.snare = 0.0
        self.hihat = 0.0

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=2.0)