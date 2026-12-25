#peaks usage >> infinite.samadhi: https://aistudio.google.com/app/u/2/prompts/1h5HaLM4nvUDbqOznXEdByUr4uhthjWjV

# v5_32-bit_pygame_mini_audio_player.py

# XboxControllerRumble opens up vibrotactile music perception
# see Haptics_in_Multisensory_Music_Experience_(vibrotactile).md

# 2.0 Stereo        >> SUNO_load_and_EQ()
# 7.1 Multi-Channel >> ROG_Theta_71_SUNO_load_and_EQ 
# data passed onward like so: sd.play(my_song_array, samplerate=sample_rate, mapping=[1, 2, 3, 4, 5, 6, 7, 8])

import sounddevice as sd
import soundfile as sf
import keyboard
import random
import time
import os

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root_dir))

import audio_manager
import haptics_manager

def Get_Audio_Sync(anim_data_1, anim_data_2, anim_data_3, 
                   anim_data_index_1, anim_data_index_2, anim_data_index_3,
                   anim_max_index_1, anim_max_index_2, anim_max_index_3,
                   prev_amplitude_bass, prev_amplitude_snare, prev_amplitude_hihat,
                   audio_time_elapsed):

    DEBUG = 1

#    THRESHOLD_BASS = 0.40
#    THRESHOLD_BASS_NEGATIVE = 0.40
#    THRESHOLD_BASS_POSITIVE = 0.50
#    THRESHOLD_SNARE = 0.40
#    THRESHOLD_HIHAT = 0.40

    THRESHOLD_BASS = 0.30
    THRESHOLD_BASS_NEGATIVE = 0.30
    THRESHOLD_BASS_POSITIVE = 0.40
    THRESHOLD_SNARE = 0.30
    THRESHOLD_HIHAT = 0.30

    #______________________________________________________________________________________________________
    #___AUDIO_SYNC_________
    # 1. Determine the glitch/zoom effect ONCE for the entire frame

    apply_flash_1 = apply_flash_2 = apply_flash_3 = False

    #______________________
    # Create a temporary variable to hold the highest spike we find this frame
    highest_bass_this_frame  = 0.0
    highest_snare_this_frame = 0.0
    highest_hihat_this_frame = 0.0

    # Fast-forward our CSV data index to match the song's current time
    # This ensures the visuals stay perfectly in sync even if the frame rate drops
    #___BASS_______________
    while anim_data_index_1 < anim_max_index_1 and anim_data_1[anim_data_index_1 + 1][0] < audio_time_elapsed:
        anim_data_index_1 += 1

        # Check if this skipped frame had a high amplitude
        if anim_data_1[anim_data_index_1][1] > highest_bass_this_frame:
            highest_bass_this_frame = anim_data_1[anim_data_index_1][1]

    # Now, current_amplitude_bass will never "miss" a spike between visual frames!
    current_amplitude_bass = highest_bass_this_frame

    if current_amplitude_bass >= THRESHOLD_BASS:
        bass_amplitude_delta = round(current_amplitude_bass - prev_amplitude_bass, 4)
        prev_amplitude_bass = current_amplitude_bass
    else:
        bass_amplitude_delta = 0

    #___SNARE______________
    while anim_data_index_2 < anim_max_index_2 and anim_data_2[anim_data_index_2 + 1][0] < audio_time_elapsed:
        anim_data_index_2 += 1
        if anim_data_2[anim_data_index_2][1] > highest_snare_this_frame:
            highest_snare_this_frame = anim_data_2[anim_data_index_2][1]
    current_amplitude_snare = highest_snare_this_frame

    if current_amplitude_snare >= THRESHOLD_SNARE:
        snare_amplitude_delta = round(current_amplitude_snare - prev_amplitude_snare, 4)
        prev_amplitude_snare = current_amplitude_snare
    else:
        snare_amplitude_delta = 0

    #___HIHAT______________
    while anim_data_index_3 < anim_max_index_3 and anim_data_3[anim_data_index_3 + 1][0] < audio_time_elapsed:
        anim_data_index_3 += 1
        if anim_data_3[anim_data_index_3][1] > highest_hihat_this_frame:
            highest_hihat_this_frame = anim_data_3[anim_data_index_3][1]
    current_amplitude_hihat = highest_hihat_this_frame

    if current_amplitude_hihat >= THRESHOLD_HIHAT:
        hihat_amplitude_delta = round(current_amplitude_hihat - prev_amplitude_hihat, 4)
        prev_amplitude_hihat = current_amplitude_hihat
    else:
        hihat_amplitude_delta = 0

    bass_snare_delta  = abs(bass_amplitude_delta - snare_amplitude_delta)
    bass_hihat_delta  = abs(bass_amplitude_delta - hihat_amplitude_delta)
    snare_hihat_delta = abs(snare_amplitude_delta - hihat_amplitude_delta)

    #______________________________________________________________________________________________________
    #___COMPUTE THE FLASH EFFECT INTENSITY___

    if current_amplitude_bass >= (THRESHOLD_BASS-0.10) and bass_amplitude_delta >= 0.010:
        if current_amplitude_bass >= THRESHOLD_BASS_POSITIVE:

            apply_flash_1 = True
            if DEBUG: print(f"  BASS_STATE_2: {current_amplitude_bass:.4f}")
            if bass_amplitude_delta < 0.1:
                if DEBUG: print(f"  >>>> bass_delta: {bass_amplitude_delta:.4f}\n   prev {prev_amplitude_bass:.4f}\n   curr: {current_amplitude_bass:.4f}")

    if current_amplitude_snare >= THRESHOLD_SNARE and \
       snare_amplitude_delta >= 0.035 and \
       bass_snare_delta > 0.035 and bass_hihat_delta > 0.065:
        
        apply_flash_2 = True
        if DEBUG: print(f"  SNARE_STATE_2: {current_amplitude_snare:.4f}")
        if DEBUG: print(f"  BASS_SNARE_DELTA: {bass_snare_delta:.4f}")
        if snare_amplitude_delta < 0.1:
            if DEBUG: print(f"  >>>> snare_delta: {snare_amplitude_delta:.4f}\n   prev {prev_amplitude_snare:.4f}\n   curr: {current_amplitude_snare:.4f}")

    if current_amplitude_hihat >= THRESHOLD_HIHAT and \
       hihat_amplitude_delta >= 0.040:

        apply_flash_3 = True
        if DEBUG: print(f"HIHAT_STATE_1: {current_amplitude_hihat:.4f}")
        if DEBUG: print(f"  BASS_HIHAT_DELTA: {bass_hihat_delta:.4f}")
        if DEBUG: print(f"  SNARE_HIHAT_DELTA: {snare_hihat_delta:.4f}")
        if hihat_amplitude_delta < 0.1:
            if DEBUG: print(f"  >>>> hihat_delta: {hihat_amplitude_delta:.4f}\n   prev {prev_amplitude_hihat:.4f}\n   curr: {current_amplitude_hihat:.4f}")

    #______________________________________________________________________________________________________
    #___APPLY_FLASH_EFFECT___

    sync_value_bass  = sync_value_snare = sync_value_hihat = 0.0

    #__OPTIMIZED__
    if apply_flash_1 and apply_flash_2 and apply_flash_3:
        sync_value_bass  = 0.10 + math.sqrt(max(current_amplitude_bass, current_amplitude_snare, current_amplitude_hihat))
        sync_value_snare = 0.10 + math.sqrt(max(current_amplitude_bass, current_amplitude_snare, current_amplitude_hihat))
        sync_value_hihat = 0.10 + math.sqrt(max(current_amplitude_bass, current_amplitude_snare, current_amplitude_hihat))
    elif apply_flash_1 and apply_flash_2:
        sync_value_bass  = 0.10 + math.sqrt(max(current_amplitude_bass, current_amplitude_snare))
        sync_value_snare = 0.10 + math.sqrt(max(current_amplitude_bass, current_amplitude_snare))
        sync_value_hihat = 0.00
    elif apply_flash_1 and apply_flash_3:
        sync_value_bass  = 0.10 + math.sqrt(max(current_amplitude_bass, current_amplitude_hihat))
        sync_value_snare = 0.00
        sync_value_hihat = 0.10 + math.sqrt(max(current_amplitude_bass, current_amplitude_hihat))
    elif apply_flash_2 and apply_flash_3:
        sync_value_bass  = 0.00
        sync_value_snare = 0.10 + math.sqrt(max(current_amplitude_snare, current_amplitude_hihat))
        sync_value_hihat = 0.10 + math.sqrt(max(current_amplitude_snare, current_amplitude_hihat))
    else:
        if apply_flash_1: # BASS
            sync_value_bass  = 0.10 + math.sqrt(current_amplitude_bass)
        if apply_flash_2: # SNARE
            sync_value_snare = 0.07 + math.sqrt(current_amplitude_snare)
            sync_value_snare = max(0.0, min(1.0, sync_value_snare))
        if apply_flash_3: # HIHAT
            sync_value_hihat = 0.10 + math.sqrt(current_amplitude_hihat)

    return sync_value_bass, sync_value_snare, sync_value_hihat, \
           prev_amplitude_bass, prev_amplitude_snare, prev_amplitude_hihat, \
           anim_data_index_1, anim_data_index_2, anim_data_index_3

#______________________________________________________________________________________________________
#___SSE_MASONRY_WEB_FRONTEND_INTEGRATION__SEND_DIRECT_HAPTIC_PULSES

import json
import math
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np

EQ_BYPASS_THRESHOLD_SEC = 15 * 60  # 15 minutes (900 seconds)

# --- WEB VISUAL SYNC CONFIG ---
WEB_SYNC_ENABLED = True
WEB_SYNC_HOST = "127.0.0.1"
WEB_SYNC_PORT = 8765

# Send AudioAnimationProcessor / Get_Rumble_Sync envelopes directly to the browser.
SEND_DIRECT_HAPTIC_PULSES = True

# Browser visual lead relative to AV_SYNC_OFFSET (seconds).
# Positive pulls visuals EARLIER (compensates for rAF + GPU/display latency).
# Start around ~1 frame at 60 Hz (0.016) and tune by eye/feel.
VISUAL_BROWSER_LEAD = 0.016

SSE_MIN_INTERVAL = 0.008  # Max ~125 Hz; zero blocking via latest-frame drop

class VisualPulseEnvelope:
    """Converts Get_Rumble_Sync (force, duration) hits into smooth 0..1 envelopes
    so 60 Hz browser frames never miss a beat between Python loop ticks."""
    def __init__(self):
        self.bass = 0.0
        self.snare = 0.0
        self.hihat = 0.0
        self._last_t = time.perf_counter()

    def reset(self):
        self.bass = self.snare = self.hihat = 0.0
        self._last_t = time.perf_counter()

    def update(self, bass_sync, snare_sync, hihat_sync, now):
        dt = min(0.05, max(0.001, now - self._last_t))
        self._last_t = now

        # Match the decay constants in masonry_music_sync_v6.html (11.5 / 15.0 / 22.0)
        self.bass  *= math.exp(-dt * 11.5)
        self.snare *= math.exp(-dt * 15.0)
        self.hihat *= math.exp(-dt * 22.0)

        b_f = float(bass_sync) if bass_sync else 0.0
        s_f = float(snare_sync) if snare_sync else 0.0
        h_f = float(hihat_sync) if hihat_sync else 0.0

        if b_f > 0.0:
            #b_f = b_f * 0.5
            self.bass = max(self.bass, min(1.0, b_f))
        if s_f > 0.0:
            #s_f * 0.3
            self.snare = max(self.snare, min(1.0, s_f))
        if h_f > 0.0:
            #h_f * 0.3
            self.hihat = max(self.hihat, min(1.0, h_f))

        return self.bass, self.snare, self.hihat

class AudioSpectrumExtractor:
    """Computes a zero-group-delay centered FFT and waveform directly from my_song_array."""
    def __init__(self, song_array, sample_rate, fft_size=2048, num_bins=128, num_wave=128):
        self.song_array = song_array
        self.sample_rate = float(sample_rate)
        self.fft_size = int(fft_size)
        self.half_fft = self.fft_size // 2
        self.num_samples = song_array.shape[0]
        self.int_scale = (
            float(np.iinfo(song_array.dtype).max)
            if np.issubdtype(song_array.dtype, np.integer)
            else 1.0
        )

        self.window = np.hanning(self.fft_size).astype(np.float32)
        self.win_norm = float(self.window.sum() * 0.5)

        bin_hz = self.sample_rate / self.fft_size
        n_fft_bins = self.fft_size // 2 + 1

        def band_slice(hz_min, hz_max):
            i0 = max(0, int(math.floor(hz_min / bin_hz)))
            i1 = min(n_fft_bins - 1, int(math.ceil(hz_max / bin_hz)))
            return slice(i0, max(i0, i1) + 1)

        # Match band ranges in masonry_music_sync_v6.html
        self.sl_kick_sub   = band_slice(36, 92)
        self.sl_kick_punch = band_slice(92, 165)
        self.sl_snare_lo   = band_slice(180, 360)
        self.sl_snare_hi   = band_slice(1600, 3800)
        self.sl_hihat      = band_slice(6000, 14500)

        # Match HTML power-law spectrum mapping: pow(u, 1.8) * (len * 0.65)
        u = np.linspace(0.0, 1.0, num_bins)
        self.spec_indices = np.clip(
            np.floor((u ** 1.8) * (n_fft_bins * 0.65)).astype(np.int32),
            0, n_fft_bins - 1
        )
        # Centered 1024-sample window (~21 ms) for crisp waveform trace
        half_w = self.half_fft // 2
        self.wave_indices = np.linspace(
            self.half_fft - half_w,
            self.half_fft + half_w - 1,
            num_wave
        ).astype(np.int32)

    def _to_mono_f32(self, raw):
        if raw.ndim == 1:
            mono = raw.astype(np.float32, copy=False)
        elif raw.shape[1] == 2:
            mono = raw.astype(np.float32, copy=False).mean(axis=1)
        else:
            # 7.1 layout: use front L/R to avoid surround phase cancellation
            # (mix in raw[:, 3] if ROG_Theta_71 puts dedicated LFE bass on ch 4)
            mono = raw[:, :2].astype(np.float32, copy=False).mean(axis=1)
        if self.int_scale != 1.0:
            mono = mono / self.int_scale
        return mono

    def sample_at(self, time_sec):
        center = int(time_sec * self.sample_rate)
        start = center - self.half_fft
        end = start + self.fft_size

        if start >= 0 and end <= self.num_samples:
            mono = self._to_mono_f32(self.song_array[start:end])
        else:
            mono = np.zeros(self.fft_size, dtype=np.float32)
            src_start = max(0, start)
            src_end = min(self.num_samples, end)
            if src_end > src_start:
                dst_start = src_start - start
                mono[dst_start:dst_start + (src_end - src_start)] = self._to_mono_f32(
                    self.song_array[src_start:src_end]
                )

        # Match Web Audio AnalyserNode scaling: minDecibels=-85, maxDecibels=-3
        spec_mag = np.abs(np.fft.rfft(mono * self.window)) / self.win_norm
        spec_db = 20.0 * np.log10(np.maximum(spec_mag, 1e-10))
        norm = np.clip((spec_db + 85.0) / 82.0, 0.0, 1.0)

        def band_power(sl, gamma=1.0):
            seg = norm[sl]
            if gamma != 1.0:
                seg = np.power(seg, gamma)
            return float(seg.mean() * 0.40 + seg.max() * 0.60)

        kick_sub   = band_power(self.sl_kick_sub, 2.4)
        kick_punch = band_power(self.sl_kick_punch, 2.4)
        snare = band_power(self.sl_snare_lo, 1.2) * 0.42 + band_power(self.sl_snare_hi, 1.2) * 0.58
        hihat = band_power(self.sl_hihat, 1.1)

        bins = np.round(norm[self.spec_indices] * 255.0).astype(np.uint8).tolist()
        wave = np.clip(np.round(128.0 + mono[self.wave_indices] * 127.0), 0, 255).astype(np.uint8).tolist()

        return {
            "kick_sub": round(kick_sub, 4),
            "kick_punch": round(kick_punch, 4),
            "snare": round(snare, 4),
            "hihat": round(hihat, 4),
            "bins": bins,
            "wave": wave,
        }

class WebSyncSSEServer:
    """Non-blocking latest-frame SSE server for masonry_music_sync_v6.html."""
    def __init__(self, host="127.0.0.1", port=8765):
        self.host = host
        self.port = port
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._latest_seq = 0
        self._latest_payload = b""
        self._clients = 0
        self._httpd = None

    def start(self):
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass  # Silence HTTP request logs

            def do_OPTIONS(self):
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.end_headers()

            def do_GET(self):
                if self.path.split("?", 1)[0] != "/audio-stream":
                    self.send_response(404)
                    self.end_headers()
                    return

                # Critical on Windows: disable Nagle's algorithm to avoid 40-200 ms stalls
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                except OSError:
                    return

                with bridge._cond:
                    bridge._clients += 1
                    last_seq = bridge._latest_seq

                try:
                    while not bridge._stop.is_set():
                        with bridge._cond:
                            if bridge._latest_seq == last_seq:
                                bridge._cond.wait(timeout=0.2)
                            if bridge._stop.is_set():
                                break
                            seq = bridge._latest_seq
                            payload = bridge._latest_payload

                        if seq == last_seq or not payload:
                            # Heartbeat keeps socket alive between tracks
                            self.wfile.write(b": hb\n\n")
                            self.wfile.flush()
                            continue

                        self.wfile.write(payload)
                        self.wfile.flush()
                        last_seq = seq
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    with bridge._cond:
                        bridge._clients = max(0, bridge._clients - 1)

        class ReusableServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        try:
            self._httpd = ReusableServer((self.host, self.port), Handler)
            threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
            print(f"SSE Audio Sync Bridge listening on http://{self.host}:{self.port}/audio-stream")
        except OSError as exc:
            print(f"WARNING: Could not start SSE bridge on :{self.port}: {exc}")
            self._httpd = None

    def has_clients(self):
        with self._cond:
            return self._clients > 0

    def publish(self, data_dict):
        raw = f"data: {json.dumps(data_dict, separators=(',', ':'))}\n\n".encode("utf-8")
        with self._cond:
            self._latest_seq += 1
            self._latest_payload = raw
            self._cond.notify_all()

    def publish_silence(self):
        self.publish({
            "kick_sub": 0.0, "kick_punch": 0.0, "snare": 0.0, "hihat": 0.0,
            "direct": SEND_DIRECT_HAPTIC_PULSES,
            "direct_kick": 0.0, "direct_snare": 0.0, "direct_hihat": 0.0,
        })

    def close(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
#______________________________________________________________________________________________________

exit_signal = False
PLAYLIST = False

if not PLAYLIST:
#    audio_path = "C:/SUNO_32-BIT_AUDIO/SUMMER/0 199_SUMMER.wav"
    audio_path = r"F:\FROM_SSD_U-drive\ai_music_from_yt\Galactic Genesis： Lofi Synthwave Cyberpunk with Ambient Melodic Metal [mjQy-Ax8k44].mp3"

EVERYTHING         = False
CORE_EDITION       = False
SUMMER_EDITION     = False
PSY_TRANCE_EDITION = False
HARDWAVE_EDITION   = True
CUSTOM_EDITION     = False

# DUE TO THE LACK OF STORAGE 3 PLACES
audio_base_folder_1 = "G:/SUNO_32-BIT_AUDIO" # CORE + CUSTOM
audio_base_folder_2 = "G:/SUNO_32-BIT_AUDIO" # SUMMER
audio_base_folder_3 = "G:/SUNO_32-BIT_AUDIO" # HARDWAVE + PSY_TRANCE

from audio_vars_playlist import *

# 1. Map editions to their corresponding lists, types, and base folders.
playlist_configs = [
    (CORE_EDITION,       SUNO_AUDIO_CORE,       "CORE",       audio_base_folder_1),
    (SUMMER_EDITION,     SUNO_AUDIO_SUMMER,     "SUMMER",     audio_base_folder_2),
    (PSY_TRANCE_EDITION, SUNO_AUDIO_PSY_TRANCE, "PSY_TRANCE", audio_base_folder_3),
    (HARDWAVE_EDITION,   SUNO_AUDIO_HARDWAVE,   "HARDWAVE",   audio_base_folder_3),
    (CUSTOM_EDITION,     SUNO_AUDIO_CUSTOM,     "CUSTOM",     audio_base_folder_1),
]

songs_all_random = []

# 2. Dynamically build the list
for is_active, song_list, p_type, base_folder in playlist_configs:
    # If this specific edition is active, OR we want everything:
    if is_active or EVERYTHING:
        
        # Attach the metadata to every filename on the fly
        songs_all_random.extend([
            {"filename": f, "type": p_type, "base_folder": base_folder} 
            for f in song_list
        ])
        
        # If we are NOT in EVERYTHING mode, stop checking after the first match.
        # This perfectly mimics your original 'if/elif' chain logic.
        if not EVERYTHING:
            break

# Shuffle the dictionaries
random.shuffle(songs_all_random)
print(f"{len(songs_all_random)} items in playlist")


# Query the WASAPI host API directly for the default output device
try:
    # Retrieve a tuple of all available host APIs
    all_hostapis = sd.query_hostapis()

    # Find the dictionary where 'WASAPI' is in the name
    wasapi_info = next((api for api in all_hostapis if 'WASAPI' in api['name']), None)

    # If we didn't find it, trigger the except block below
    if wasapi_info is None:
        raise ValueError("WASAPI is not available on this system.")

    wasapi_out_index = wasapi_info['default_output_device']
    
    # Get info on that specific device for your print statements
    device_info = sd.query_devices(wasapi_out_index)
    device_channels = device_info['max_output_channels']
    
    print(f" {sd.default.latency}")
    print(f"--- CURRENT PLAYBACK SETTINGS ---")
    print(f"Device Name : {device_info['name']}")
    print(f"Host API    : {wasapi_info['name']} ({wasapi_out_index})")
    print(f"Channels    : {device_channels}")
    print(f"Latency     : {device_info['default_low_output_latency']*1000:.1f} ms - {device_info['default_high_output_latency']*1000:.1f} ms")
    print(f"---------------------------------")

    # You can either set it as the global default:
    sd.default.device = wasapi_out_index
    sd.default.latency = 0.125
    print(f" {sd.default.latency}")
    
except ValueError:
    print("WASAPI is not available on this system.")

# Initialize our non-blocking rumble manager
xbox_rumble_1 = haptics_manager.XboxControllerRumble(controller_id=0)
xbox_rumble_2 = haptics_manager.XboxControllerRumble(controller_id=1)
hf8_seat = haptics_manager.HF8SerialRumble()

sse_server = None
if WEB_SYNC_ENABLED:
    sse_server = WebSyncSSEServer(host=WEB_SYNC_HOST, port=WEB_SYNC_PORT)
    sse_server.start()

if PLAYLIST:
    for i, song_data in enumerate(songs_all_random):
        # Extract the values from our dictionary
        audio_file = song_data["filename"]
        playlist_type = song_data["type"]
        base = song_data["base_folder"]
    
        # Construct the path dynamically!
        audio_path = f"{base}/{playlist_type}/{audio_file}"
        print(f"{i+1}/{len(songs_all_random)} >> audio_path: {audio_path}")

        audio_len = audio_manager.get_audio_len(audio_path)
        print(f"audio_len: {audio_len}")
        audio_time_elapsed = 0
        audio_time_elapsed_rumble_xbox = 0
        audio_time_elapsed_rumble_hf8 = 0

        #______________________________
        #___AUDIO_SYNC_THINGS__

        #anim_data_1, anim_data_2, anim_data_3 = calc_animation_data(audio_path)

        processor = audio_manager.AudioAnimationProcessor(audio_path)

        if playlist_type == "CORE" or playlist_type == "SUMMER":
            anim_data_1, anim_data_2, anim_data_3 = processor.get_all_animation_data(
                target_rms={'bass': 0.33, 'snare': 0.43, 'hihat': 0.33},
                clip_max=1.0,
            )
        else:
            anim_data_1, anim_data_2, anim_data_3 = processor.get_all_animation_data()

        anim_max_index_1 = len(anim_data_1) - 1
        anim_max_index_2 = len(anim_data_2) - 1
        anim_max_index_3 = len(anim_data_3) - 1

        prev_amplitude_bass_rumble_xbox = prev_amplitude_snare_rumble_xbox = 0
        anim_data_index_1_rumble_xbox = anim_data_index_2_rumble_xbox = anim_data_index_3_rumble_xbox = 0
        anim_max_index_1_rumble_xbox = anim_max_index_1
        anim_max_index_2_rumble_xbox = anim_max_index_2
        anim_max_index_3_rumble_xbox = anim_max_index_3

        prev_amplitude_bass_rumble_hf8 = prev_amplitude_snare_rumble_hf8 = 0
        anim_data_index_1_rumble_hf8 = anim_data_index_2_rumble_hf8 = anim_data_index_3_rumble_hf8 = 0
        anim_max_index_1_rumble_hf8 = anim_max_index_1
        anim_max_index_2_rumble_hf8 = anim_max_index_2
        anim_max_index_3_rumble_hf8 = anim_max_index_3

        #______________________________

        if device_channels > 2:
            my_song_array, sample_rate, audio_len_seconds = audio_manager.ROG_Theta_71_SUNO_load_and_EQ(
                playlist_type, 
                audio_path, 
                bass_db=2.0, 
                mid_db=2.0, 
                treble_db=2.0
            )
        else:
            # JBL
            #my_song_array, sample_rate, audio_len_seconds = audio_manager.SUNO_load_and_EQ(playlist_type, audio_path, bass_db=9.5, mid_db=0.5, treble_db=2.7)

            # AKG
            my_song_array, sample_rate, audio_len_seconds = audio_manager.SUNO_load_and_EQ(playlist_type, audio_path, bass_db=7.8, mid_db=1.8, treble_db=3.5)

        inferred_channels = my_song_array.shape[1] if my_song_array.ndim > 1 else 1
        inferred_dtype = my_song_array.dtype.name
        print(f"Audio Sample Rate : {sample_rate} Hz (Requested)")
        print(f"Audio Channels    : {inferred_channels}")
        print(f"Audio Format      : {inferred_dtype}")
    
        # Play the audio; this directly interfaces with WASAPI/DirectSound
        if inferred_channels > 2:
            AV_SYNC_OFFSET = 0.019 # 2026-12-01: THIS IS GOOD (TESTED WITHOUT VIBRATION)
            master_clock = audio_manager.AudioMasterClock(my_song_array, sample_rate)
            stream = sd.OutputStream(
                samplerate=sample_rate, 
                channels=8, 
                callback=master_clock.callback, 
                latency=0.125
            )
        else:
            AV_SYNC_OFFSET = 0.019 # 2026-12-01: THIS IS GOOD (TESTED WITHOUT VIBRATION)
            master_clock = audio_manager.AudioMasterClock(my_song_array, sample_rate)
            stream = sd.OutputStream(
                samplerate=sample_rate, 
                channels=2, 
                callback=master_clock.callback, 
                latency=0.125
            )

        #start_time = time.perf_counter()
        running = True

        prev_amplitude_bass_vis = prev_amplitude_snare_vis = prev_amplitude_hihat_vis = 0
        anim_data_index_1_vis = anim_data_index_2_vis = anim_data_index_3_vis = 0
        spectrum_extractor = AudioSpectrumExtractor(my_song_array, sample_rate)
        vis_env = VisualPulseEnvelope()
        last_sse_send = 0.0

        with stream:
            while running:

                # --- CALCULATE DELTA TIME ---
                #current_perf_time = time.perf_counter()

                # --- Use the tracked time for sync ---
                # Calculate time in seconds for timeline_manager
                master_clock_cycle = master_clock.get_dac_time(stream)
                if master_clock_cycle < 0.0: master_clock_cycle = 0.0

                visual_time_sec = max(0.0, master_clock_cycle - AV_SYNC_OFFSET + VISUAL_BROWSER_LEAD)
                audio_time_elapsed_visual = int(visual_time_sec * 1000)
            
                # Calculate time in milliseconds for audio sync
                audio_time_elapsed = int((master_clock_cycle - AV_SYNC_OFFSET) * 1000)
                audio_time_elapsed_rumble_xbox = int((master_clock_cycle + 0.029) * 1000)
                audio_time_elapsed_rumble_hf8  = int((master_clock_cycle + 0.015) * 1000)

                if audio_time_elapsed >= (audio_len*1000):
                    running = False

                # Check if ESC is pressed (works even if terminal is minimized!)
                if keyboard.is_pressed('esc'):
                    print("Skipping track...")
                    running = False
                    time.sleep(0.3)  # Tiny delay so you don't accidentally skip 5 songs in a row

                # Exit the entire player completely
                if keyboard.is_pressed('x'):
                    print("Exiting player...")
                    exit_signal = True
                    running = False
                    time.sleep(0.3)

                #______________________________________________________________________________________________________
                #___APPLY_CONTROLLER_RUMBLE___(vibrotactile)
            
                xbox_1_connected = xbox_rumble_1.is_connected()
                xbox_2_connected = xbox_rumble_2.is_connected()
                xbox_active = xbox_1_connected or xbox_2_connected
                hf8_active = hf8_seat.is_connected()

                if xbox_active:
                    _, _, _, rumble_xbox_left_sync, rumble_xbox_right_sync, \
                    prev_amplitude_bass_rumble_xbox, prev_amplitude_snare_rumble_xbox, \
                    anim_data_index_1_rumble_xbox, anim_data_index_2_rumble_xbox, \
                    anim_data_index_3_rumble_xbox = haptics_manager.Get_Rumble_Sync(
                        anim_data_1, anim_data_2, anim_data_3, 
                        anim_data_index_1_rumble_xbox, anim_data_index_2_rumble_xbox, anim_data_index_3_rumble_xbox,
                        anim_max_index_1_rumble_xbox, anim_max_index_2_rumble_xbox, anim_max_index_3_rumble_xbox,
                        prev_amplitude_bass_rumble_xbox, prev_amplitude_snare_rumble_xbox,
                        audio_time_elapsed_rumble_xbox
                    )

                    target_left_force, target_left_duration = rumble_xbox_left_sync
                    target_right_force, target_right_duration = rumble_xbox_right_sync

                    if target_left_force > 0.0 or target_right_force > 0.0: 
                        print(f"L: {rumble_xbox_left_sync} | R: {rumble_xbox_right_sync}")

                    # 2. Finally, apply the requested rumbles!
                    if target_left_force > 0.7 and target_right_force > 0.7:
                        if xbox_1_connected:
                            xbox_rumble_1.rumble_left(force=1.0, duration=0.09) #duration=0.08)
                            xbox_rumble_1.rumble_right(force=1.0, duration=0.09) # duration=0.08)
                        if xbox_2_connected:
                            xbox_rumble_2.rumble_left(force=1.0, duration=0.09) #duration=0.08)
                            xbox_rumble_2.rumble_right(force=1.0, duration=0.09) #duration=0.08)
                    else:
                        if target_left_force > 0.0:
                            if xbox_1_connected:
                                xbox_rumble_1.rumble_left(force=target_left_force, duration=target_left_duration)
                            if xbox_2_connected:
                                xbox_rumble_2.rumble_left(force=target_left_force, duration=target_left_duration)

                        if target_right_force > 0.0:
                            if xbox_1_connected:
                                xbox_rumble_1.rumble_right(force=target_right_force, duration=target_right_duration)
                            if xbox_2_connected:
                                xbox_rumble_2.rumble_right(force=target_right_force, duration=target_right_duration)

                    # 3. Always run update to handle shutting them down when timers expire
                    if xbox_1_connected:
                        xbox_rumble_1.update()
                    if xbox_2_connected:
                        xbox_rumble_2.update()

                if hf8_active:
                    rumble_hf8_bass, rumble_hf8_snare, rumble_hf8_hihat, _, _, \
                    prev_amplitude_bass_rumble_hf8, prev_amplitude_snare_rumble_hf8, \
                    anim_data_index_1_rumble_hf8, anim_data_index_2_rumble_hf8, \
                    anim_data_index_3_rumble_hf8 = haptics_manager.Get_Rumble_Sync(
                        anim_data_1, anim_data_2, anim_data_3, 
                        anim_data_index_1_rumble_hf8, anim_data_index_2_rumble_hf8, anim_data_index_3_rumble_hf8,
                        anim_max_index_1_rumble_hf8, anim_max_index_2_rumble_hf8, anim_max_index_3_rumble_hf8,
                        prev_amplitude_bass_rumble_hf8, prev_amplitude_snare_rumble_hf8,
                        audio_time_elapsed_rumble_hf8
                    )

                    if rumble_hf8_bass[0] > 0.7 and max(rumble_hf8_snare[0], rumble_hf8_hihat[0]) > 0.7:
                        #hf8_seat.update(bass_sync=(1.0, 0.08), snare_sync=(1.0, 0.08), hihat_sync=(1.0, 0.08))
                        hf8_seat.update(bass_sync=(1.0, 0.09), snare_sync=(1.0, 0.09), hihat_sync=(1.0, 0.09)) 
                    else:
                        hf8_seat.update(bass_sync=rumble_hf8_bass, snare_sync=rumble_hf8_snare, hihat_sync=rumble_hf8_hihat) 

                if sse_server is not None:
                    # Always advance visual indices so mid-song browser connects stay locked
                    rumble_vis_bass, rumble_vis_snare, rumble_vis_hihat, \
                    prev_amplitude_bass_vis, prev_amplitude_snare_vis, prev_amplitude_hihat_vis, \
                    anim_data_index_1_vis, anim_data_index_2_vis, \
                    anim_data_index_3_vis = Get_Audio_Sync(
                        anim_data_1, anim_data_2, anim_data_3,
                        anim_data_index_1_vis, anim_data_index_2_vis, anim_data_index_3_vis,
                        anim_max_index_1, anim_max_index_2, anim_max_index_3,
                        prev_amplitude_bass_vis, prev_amplitude_snare_vis, prev_amplitude_hihat_vis,
                        audio_time_elapsed_visual
                    )
                    vis_b, vis_s, vis_h = vis_env.update(
                        rumble_vis_bass, rumble_vis_snare, rumble_vis_hihat, master_clock_cycle
                    )

                    # Skip FFT & JSON serialization completely when no browser tab is connected
                    if sse_server.has_clients() and (master_clock_cycle - last_sse_send) >= SSE_MIN_INTERVAL:
                        packet = spectrum_extractor.sample_at(visual_time_sec)
                        packet["direct"] = SEND_DIRECT_HAPTIC_PULSES
                        packet["direct_kick"] = round(vis_b, 4)
                        packet["direct_snare"] = round(vis_s, 4)
                        packet["direct_hihat"] = round(vis_h, 4)
                        sse_server.publish(packet)
                        last_sse_send = master_clock_cycle

                # 4. CRITICAL: Prevent the while-loop from maxing out your CPU!
                time.sleep(0.01)

        if exit_signal:
            break

        # 5. Cleanly shut down the mixer when done
        hf8_seat.stop()
        xbox_rumble_1.stop()
        xbox_rumble_2.stop()

        # Stop asking the callback for data and let it finish its current cycle
        stream.stop()
        stream.close()    # Close the connection to WASAPI/PortAudio completely

        if sse_server is not None:
            sse_server.publish_silence()
        del spectrum_extractor  # Release reference so del my_song_array actually frees RAM!

        del my_song_array # Free up RAM by deleting song audio data

    hf8_seat.close()

else:

    playlist_type = "SUMMER"

    audio_len = audio_manager.get_audio_len(audio_path)
    print(f"audio_len: {audio_len}")
    bypass_eq = audio_len > EQ_BYPASS_THRESHOLD_SEC
    if bypass_eq:
        print(f"Track is longer than {EQ_BYPASS_THRESHOLD_SEC // 60} min ({audio_len / 60:.1f} min) -> bypassing EQ & stereo widening.")

    audio_time_elapsed = 0
    audio_time_elapsed_rumble_xbox = 0
    audio_time_elapsed_rumble_hf8 = 0

    #______________________________
    #___AUDIO_SYNC_THINGS__

    processor = audio_manager.AudioAnimationProcessor(audio_path)

    anim_data_1, anim_data_2, anim_data_3 = processor.get_all_animation_data(
        target_rms={'bass': 0.33, 'snare': 0.43, 'hihat': 0.33},
        clip_max=1.0,
    )

    #anim_data_1, anim_data_2, anim_data_3 = processor.get_all_animation_data()

    anim_max_index_1 = len(anim_data_1) - 1
    anim_max_index_2 = len(anim_data_2) - 1
    anim_max_index_3 = len(anim_data_3) - 1

    prev_amplitude_bass_rumble_xbox = prev_amplitude_snare_rumble_xbox = 0
    anim_data_index_1_rumble_xbox = anim_data_index_2_rumble_xbox = anim_data_index_3_rumble_xbox = 0
    anim_max_index_1_rumble_xbox = anim_max_index_1
    anim_max_index_2_rumble_xbox = anim_max_index_2
    anim_max_index_3_rumble_xbox = anim_max_index_3

    prev_amplitude_bass_rumble_hf8 = prev_amplitude_snare_rumble_hf8 = 0
    anim_data_index_1_rumble_hf8 = anim_data_index_2_rumble_hf8 = anim_data_index_3_rumble_hf8 = 0
    anim_max_index_1_rumble_hf8 = anim_max_index_1
    anim_max_index_2_rumble_hf8 = anim_max_index_2
    anim_max_index_3_rumble_hf8 = anim_max_index_3

    #______________________________

    if bypass_eq:
        # Read straight as C-contiguous float32 so AudioMasterClock won't duplicate it
        my_song_array, sample_rate = sf.read(audio_path, dtype='float32', always_2d=True)
        if my_song_array.shape[1] == 1:
            # Promote mono to stereo so the 2-channel OutputStream doesn't hit a shape mismatch
            my_song_array = np.repeat(my_song_array, 2, axis=1)
        audio_len_seconds = len(my_song_array) / sample_rate
    elif device_channels > 2:
       my_song_array, sample_rate, audio_len_seconds = audio_manager.ROG_Theta_71_SUNO_load_and_EQ(
            playlist_type, 
            audio_path, 
            bass_db=2.0, 
            mid_db=2.0, 
            treble_db=2.0
        )
    else:
        # JBL
        #my_song_array, sample_rate, audio_len_seconds = audio_manager.SUNO_load_and_EQ(playlist_type, audio_path, bass_db=9.5, mid_db=0.5, treble_db=2.7)

        # AKG
        my_song_array, sample_rate, audio_len_seconds = audio_manager.SUNO_load_and_EQ(playlist_type, audio_path, bass_db=7.8, mid_db=1.8, treble_db=3.5)

    inferred_channels = my_song_array.shape[1] if my_song_array.ndim > 1 else 1
    inferred_dtype = my_song_array.dtype.name
    print(f"Audio Sample Rate : {sample_rate} Hz (Requested)")
    print(f"Audio Channels    : {inferred_channels}")
    print(f"Audio Format      : {inferred_dtype}")
    
    # Play the audio; this directly interfaces with WASAPI/DirectSound
    if inferred_channels > 2:
        AV_SYNC_OFFSET = 0.019 # 2026-12-01: THIS IS GOOD (TESTED WITHOUT VIBRATION)
        master_clock = audio_manager.AudioMasterClock(my_song_array, sample_rate)
        stream = sd.OutputStream(
            samplerate=sample_rate, 
            channels=8, 
            callback=master_clock.callback, 
            latency=0.125
        )
    else:
        AV_SYNC_OFFSET = 0.019 # 2026-12-01: THIS IS GOOD (TESTED WITHOUT VIBRATION)
        master_clock = audio_manager.AudioMasterClock(my_song_array, sample_rate)
        stream = sd.OutputStream(
            samplerate=sample_rate, 
            channels=2, 
            callback=master_clock.callback, 
            latency=0.125
        )

    #start_time = time.perf_counter()
    running = True

    prev_amplitude_bass_vis = prev_amplitude_snare_vis = prev_amplitude_hihat_vis = 0
    anim_data_index_1_vis = anim_data_index_2_vis = anim_data_index_3_vis = 0
    spectrum_extractor = AudioSpectrumExtractor(my_song_array, sample_rate)
    vis_env = VisualPulseEnvelope()
    last_sse_send = 0.0

    with stream:
        while running:

            # --- CALCULATE DELTA TIME ---
            #current_perf_time = time.perf_counter()

            # --- Use the tracked time for sync ---
            # Calculate time in seconds for timeline_manager
            master_clock_cycle = master_clock.get_dac_time(stream)
            if master_clock_cycle < 0.0: master_clock_cycle = 0.0

            visual_time_sec = max(0.0, master_clock_cycle - AV_SYNC_OFFSET + VISUAL_BROWSER_LEAD)
            audio_time_elapsed_visual = int(visual_time_sec * 1000)
            
            # Calculate time in milliseconds for audio sync
            audio_time_elapsed = int((master_clock_cycle - AV_SYNC_OFFSET) * 1000)
            audio_time_elapsed_rumble_xbox = int((master_clock_cycle + 0.029) * 1000)
            audio_time_elapsed_rumble_hf8  = int((master_clock_cycle + 0.015) * 1000)

            if audio_time_elapsed >= (audio_len*1000):
                running = False

            # Check if ESC is pressed (works even if terminal is minimized!)
            if keyboard.is_pressed('esc'):
                print("Skipping track...")
                running = False
                time.sleep(0.3)  # Tiny delay so you don't accidentally skip 5 songs in a row

            # Exit the entire player completely
            if keyboard.is_pressed('x'):
                print("Exiting player...")
                exit_signal = True
                running = False
                time.sleep(0.3)

            #______________________________________________________________________________________________________
            #___APPLY_CONTROLLER_RUMBLE___(vibrotactile)

            xbox_1_connected = xbox_rumble_1.is_connected()
            xbox_2_connected = xbox_rumble_2.is_connected()
            xbox_active = xbox_1_connected or xbox_2_connected
            hf8_active = hf8_seat.is_connected()

            if xbox_active:
                _, _, _, rumble_xbox_left_sync, rumble_xbox_right_sync, \
                prev_amplitude_bass_rumble_xbox, prev_amplitude_snare_rumble_xbox, \
                anim_data_index_1_rumble_xbox, anim_data_index_2_rumble_xbox, \
                anim_data_index_3_rumble_xbox = haptics_manager.Get_Rumble_Sync(
                    anim_data_1, anim_data_2, anim_data_3, 
                    anim_data_index_1_rumble_xbox, anim_data_index_2_rumble_xbox, anim_data_index_3_rumble_xbox,
                    anim_max_index_1_rumble_xbox, anim_max_index_2_rumble_xbox, anim_max_index_3_rumble_xbox,
                    prev_amplitude_bass_rumble_xbox, prev_amplitude_snare_rumble_xbox,
                    audio_time_elapsed_rumble_xbox
                )

                target_left_force, target_left_duration = rumble_xbox_left_sync
                target_right_force, target_right_duration = rumble_xbox_right_sync

                if target_left_force > 0.0 or target_right_force > 0.0: 
                    print(f"L: {rumble_xbox_left_sync} | R: {rumble_xbox_right_sync}")

                # 2. Finally, apply the requested rumbles!
                if target_left_force > 0.7 and target_right_force > 0.7:
                    if xbox_1_connected:
                        xbox_rumble_1.rumble_left(force=1.0, duration=0.09) #duration=0.08)
                        xbox_rumble_1.rumble_right(force=1.0, duration=0.09) # duration=0.08)
                    if xbox_2_connected:
                        xbox_rumble_2.rumble_left(force=1.0, duration=0.09) #duration=0.08)
                        xbox_rumble_2.rumble_right(force=1.0, duration=0.09) #duration=0.08)
                else:
                    if target_left_force > 0.0:
                        if xbox_1_connected:
                            xbox_rumble_1.rumble_left(force=target_left_force, duration=target_left_duration)
                        if xbox_2_connected:
                            xbox_rumble_2.rumble_left(force=target_left_force, duration=target_left_duration)

                    if target_right_force > 0.0:
                        if xbox_1_connected:
                            xbox_rumble_1.rumble_right(force=target_right_force, duration=target_right_duration)
                        if xbox_2_connected:
                            xbox_rumble_2.rumble_right(force=target_right_force, duration=target_right_duration)

                # 3. Always run update to handle shutting them down when timers expire
                if xbox_1_connected:
                    xbox_rumble_1.update()
                if xbox_2_connected:
                    xbox_rumble_2.update()

            if hf8_active:
                rumble_hf8_bass, rumble_hf8_snare, rumble_hf8_hihat, _, _, \
                prev_amplitude_bass_rumble_hf8, prev_amplitude_snare_rumble_hf8, \
                anim_data_index_1_rumble_hf8, anim_data_index_2_rumble_hf8, \
                anim_data_index_3_rumble_hf8 = haptics_manager.Get_Rumble_Sync(
                    anim_data_1, anim_data_2, anim_data_3, 
                    anim_data_index_1_rumble_hf8, anim_data_index_2_rumble_hf8, anim_data_index_3_rumble_hf8,
                    anim_max_index_1_rumble_hf8, anim_max_index_2_rumble_hf8, anim_max_index_3_rumble_hf8,
                    prev_amplitude_bass_rumble_hf8, prev_amplitude_snare_rumble_hf8,
                    audio_time_elapsed_rumble_hf8
                )

                if rumble_hf8_bass[0] > 0.7 and max(rumble_hf8_snare[0], rumble_hf8_hihat[0]) > 0.7:
                    #hf8_seat.update(bass_sync=(1.0, 0.08), snare_sync=(1.0, 0.08), hihat_sync=(1.0, 0.08))
                    hf8_seat.update(bass_sync=(1.0, 0.09), snare_sync=(1.0, 0.09), hihat_sync=(1.0, 0.09)) 
                else:
                    hf8_seat.update(bass_sync=rumble_hf8_bass, snare_sync=rumble_hf8_snare, hihat_sync=rumble_hf8_hihat)

            if sse_server is not None:
                # Always advance visual indices so mid-song browser connects stay locked
                rumble_vis_bass, rumble_vis_snare, rumble_vis_hihat, \
                prev_amplitude_bass_vis, prev_amplitude_snare_vis, prev_amplitude_hihat_vis, \
                anim_data_index_1_vis, anim_data_index_2_vis, \
                anim_data_index_3_vis = Get_Audio_Sync(
                    anim_data_1, anim_data_2, anim_data_3,
                    anim_data_index_1_vis, anim_data_index_2_vis, anim_data_index_3_vis,
                    anim_max_index_1, anim_max_index_2, anim_max_index_3,
                    prev_amplitude_bass_vis, prev_amplitude_snare_vis, prev_amplitude_hihat_vis,
                    audio_time_elapsed_visual
                )
                vis_b, vis_s, vis_h = vis_env.update(
                    rumble_vis_bass, rumble_vis_snare, rumble_vis_hihat, master_clock_cycle
                )

                # Skip FFT & JSON serialization completely when no browser tab is connected
                if sse_server.has_clients() and (master_clock_cycle - last_sse_send) >= SSE_MIN_INTERVAL:
                    packet = spectrum_extractor.sample_at(visual_time_sec)
                    packet["direct"] = SEND_DIRECT_HAPTIC_PULSES
                    packet["direct_kick"] = round(vis_b, 4)
                    packet["direct_snare"] = round(vis_s, 4)
                    packet["direct_hihat"] = round(vis_h, 4)
                    sse_server.publish(packet)
                    last_sse_send = master_clock_cycle

            # 4. CRITICAL: Prevent the while-loop from maxing out your CPU!
            time.sleep(0.01)

    # 5. Cleanly shut down the mixer when done
    hf8_seat.stop()
    hf8_seat.close()
    xbox_rumble_1.stop()
    xbox_rumble_2.stop()

    # Stop asking the callback for data and let it finish its current cycle
    stream.stop()
    stream.close()    # Close the connection to WASAPI/PortAudio completely

    if sse_server is not None:
        sse_server.publish_silence()
    del spectrum_extractor  # Release reference so del my_song_array actually frees RAM!

    del my_song_array # Free up RAM by deleting song audio data