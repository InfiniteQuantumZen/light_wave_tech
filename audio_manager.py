# audio_manager.py

#______________________________________________________________________________________________________
#___GENERAL_AUDIO_STUFF________________

import csv
import numpy as np
import pandas as pd
from mutagen.mp3 import MP3

def get_audio_len(audio_path):
    # This reads the metadata without loading the whole heavy file into memory
    info = sf.info(audio_path)
    return info.duration  # Returns length in seconds

def get_audio_len_mp3(mp3_path):  
    audio = MP3(mp3_path)
    # audio.info.length returns the duration in seconds as a float
    duration_seconds = int(audio.info.length)
    return duration_seconds

def _format_and_normalize_animation_df(df, amp_col, gain=None, target_rms=None, max_gain=5.0, clip_max=None, label=None):
    """
    Rounds Time_ms to integer milliseconds, optionally RMS-normalizes,
    groups by max amplitude per ms, applies gain/clipping, and returns
    [(time_ms, amplitude), ...].
    """
    df = df[['Time_ms', amp_col]].copy()
    df['Time_ms'] = df['Time_ms'].round().astype(int)

    # Compute RMS on mean-grouped values before max-grouping for consistent power reading
    if target_rms is not None and gain is None:
        mean_series = df.groupby('Time_ms')[amp_col].mean().to_numpy(dtype=float)
        file_rms = float(np.sqrt(np.mean(mean_series ** 2))) if len(mean_series) > 0 else 0.0

        if file_rms > 0 and file_rms < target_rms:
            gain = min(target_rms / file_rms, max_gain)  # max_gain prevents amplifying pure silence
        else:
            gain = 1.0

        tag = f" [{label}]" if label else ""
        print(f"Auto-scaling{tag}: File RMS={file_rms:.5f}, Target RMS={target_rms:.5f} -> Gain={gain:.3f}x")

    df = df.groupby('Time_ms', as_index=False)[amp_col].max()

    if gain is not None and gain != 1.0:
        df[amp_col] = df[amp_col] * gain

        if clip_max is not None:
            df[amp_col] = df[amp_col].clip(upper=clip_max)

    return list(df.itertuples(index=False, name=None))

# --- For per-calculated csv files ---
def load_animation_data(filepath, gain=None, target_rms=None, max_gain=5.0, clip_max=None):
    """
    2026-11-27: Added normalization for SUNO v5 and v6 to quite match 
    each other and also to combat the variability within the v5 quality 
    of instrument separation (or the lack thereof).
    """
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    data = _format_and_normalize_animation_df(
        df,
        amp_col='Bass_Amplitude',
        gain=gain,
        target_rms=target_rms,
        max_gain=max_gain,
        clip_max=clip_max,
    )
    print("Import successful. Data grouped, scaled, and converted to a list of tuples.")
    return data

# --- For real-time audio usage without loading from csv ---
import librosa
import scipy.signal

class AudioAnimationProcessor:
    def __init__(self, audio_path, hop_length=128, n_fft=8192, chunk_frames=1024):
        """
        Initializes the processor without loading the full audio file or
        storing the full STFT matrix in RAM.
        """
        self.audio_path = audio_path
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.chunk_frames = chunk_frames

        if self.chunk_frames < 1:
            raise ValueError(f"chunk_frames must be >= 1, got {self.chunk_frames}")
        if self.hop_length > self.n_fft:
            raise ValueError(
                f"hop_length ({self.hop_length}) must be <= n_fft ({self.n_fft}) for chunked STFT."
            )
        if not os.path.exists(self.audio_path):
            raise FileNotFoundError(f"Audio file not found: {self.audio_path}")

        info = sf.info(self.audio_path)
        self.sr = info.samplerate
        self.freqs = librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)
        self.times_ms = None  # Populated during streaming extraction

    def _compute_band_envelopes(self, bands):
        """
        Reads audio sequentially in small chunks, computes chunked STFT with
        exact zero-padding matching librosa.stft(..., center=True, pad_mode='constant'),
        reduces each frequency band immediately, and discards the STFT chunk.
        """
        band_indices = {
            name: np.where((self.freqs >= fmin) & (self.freqs <= fmax))[0]
            for name, fmin, fmax in bands
        }
        band_chunks = {name: [] for name, _, _ in bands}

        pad = self.n_fft // 2
        # Number of samples needed in `buffer` to emit `chunk_frames` STFT frames
        target_buffer_len = self.n_fft + (self.chunk_frames - 1) * self.hop_length

        # Pre-seed with left padding zeros
        buffer = np.zeros(pad, dtype=np.float32)
        total_frames = 0
        eof = False

        print(f"Streaming audio & computing chunked STFT: {self.audio_path}...")
        with sf.SoundFile(self.audio_path, mode='r') as audio_file:
            while True:
                if not eof:
                    to_read = max(0, target_buffer_len - len(buffer))
                    if to_read > 0:
                        raw = audio_file.read(to_read, dtype='float32', always_2d=True)
                        if len(raw) > 0:
                            mono = raw.mean(axis=1) if raw.shape[1] > 1 else raw[:, 0]
                            buffer = np.concatenate((buffer, mono))
                        if len(raw) < to_read:
                            # Hit EOF: append right padding zeros once
                            buffer = np.concatenate((buffer, np.zeros(pad, dtype=np.float32)))
                            eof = True

                if len(buffer) < self.n_fft:
                    break

                # center=False because left/right padding is handled explicitly above
                D_chunk = librosa.stft(
                    buffer,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    center=False,
                )
                n_chunk_frames = D_chunk.shape[1]
                total_frames += n_chunk_frames

                for name, idx in band_indices.items():
                    if len(idx) == 0:
                        band_chunks[name].append(np.zeros(n_chunk_frames, dtype=np.float32))
                    else:
                        # Slice before np.abs() to avoid allocating a full magnitude matrix
                        mag_band = np.abs(D_chunk[idx, :])
                        band_chunks[name].append(np.mean(mag_band, axis=0, dtype=np.float32))

                if eof:
                    break

                # Drop consumed samples while keeping the exact overlap for the next frame
                buffer = buffer[n_chunk_frames * self.hop_length:]

        frames = np.arange(total_frames)
        times_sec = librosa.frames_to_time(frames, sr=self.sr, hop_length=self.hop_length)
        self.times_ms = times_sec * 1000.0

        envelopes = {}
        for name, _, _ in bands:
            env = np.concatenate(band_chunks[name]) if band_chunks[name] else np.zeros(0, dtype=np.float32)

            # Global normalization across the full track (safe for silence)
            max_amp = np.max(env) if env.size > 0 else 0.0
            if max_amp > 0:
                env = env / max_amp
            envelopes[name] = env

        return envelopes

    def extract_band(self, fmin, fmax):
        """
        Streams the file and returns the curve for a single frequency band.
        For multiple bands, use get_all_animation_data() so the file is read once.
        """
        audio_envelope = self._compute_band_envelopes([('band', fmin, fmax)])['band']

        peaks, _ = scipy.signal.find_peaks(audio_envelope, distance=10, prominence=0.2)
        hit_times = self.times_ms[peaks]

        df_continuous = pd.DataFrame({
            'Time_ms': self.times_ms,
            'Audio_Amplitude': audio_envelope,
        })
        return hit_times, df_continuous

    @staticmethod
    def _resolve_band_param(param, band_name, default=None):
        if isinstance(param, dict):
            return param.get(band_name, default)
        return param

    def _format_for_animation(
        self,
        df,
        gain=None,
        target_rms=None,
        max_gain=5.0,
        clip_max=None,
        label=None,
    ):
        return _format_and_normalize_animation_df(
            df,
            amp_col='Audio_Amplitude',
            gain=gain,
            target_rms=target_rms,
            max_gain=max_gain,
            clip_max=clip_max,
            label=label,
        )

    def get_all_animation_data(self, gain=None, target_rms=None, max_gain=5.0, clip_max=None):
        """
        Extracts Bass, Snare, and Hi-Hat data in a single streaming pass
        and formats it for animation.
        `gain`, `target_rms`, `max_gain`, and `clip_max` can each be a single
        value applied to all bands, or a dict keyed by 'bass', 'snare', 'hihat'.
        """
        bands = [
            ('bass',  20,   200),
            ('snare', 200,  4000),
            ('hihat', 4000, 20000),
        ]

        envelopes = self._compute_band_envelopes(bands)

        results = {}
        for name, _, _ in bands:
            print(f"Formatting {name}...")
            band_df = pd.DataFrame({
                'Time_ms': self.times_ms,
                'Audio_Amplitude': envelopes[name],
            })
            results[name] = self._format_for_animation(
                band_df,
                gain=self._resolve_band_param(gain, name),
                target_rms=self._resolve_band_param(target_rms, name),
                max_gain=self._resolve_band_param(max_gain, name, default=5.0),
                clip_max=self._resolve_band_param(clip_max, name),
                label=name,
            )

        print("Import successful. Data grouped, scaled, and converted to a list of tuples.")
        return results['bass'], results['snare'], results['hihat']

#______________________________________________________________________________________________________
#___AUDIO_DSP__________________________

from scipy.signal import butter, lfilter, sosfiltfilt
import pyloudnorm as pyln
import sounddevice as sd
import soundfile as sf

# --- DSP Crossover Function ---
def create_lowpass_filter(cutoff, fs, order=4):
    """
    Creates a Butterworth Low-Pass Filter.
    Standard THX crossover is 80Hz, standard Dolby LFE limit is 120Hz.
    Order=4 creates a steep 24dB/octave slope.
    """
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

# --- FOR_STEREO_WIDENING_PURPOSES::SUNO_load_and_EQ ---
from stereo_widener.velvet import *
from stereo_widener.allpass import *
from stereo_widener.widener import *

def SUNO_load_and_EQ(playlist_type, audio_path, target_lufs=-13.0, bass_db=0.0, mid_db=0.0, treble_db=0.0):
    # 1. Read the 32-bit WAV as a 32-bit float array
    # float32 gives 144+ dB of dynamic range, perfect for DSP and WASAPI
    data, fs = sf.read(audio_path, dtype='float32')

    # 2. Measure the current LUFS
    meter = pyln.Meter(fs)
    current_loudness = meter.integrated_loudness(data)

    # This finds the volume variance and normalizes it.
    delta_db = target_lufs - current_loudness

    # Adjust your predefined EQ values with the delta
    adjusted_bass_db = bass_db + delta_db
    adjusted_mid_db = mid_db + delta_db
    adjusted_treble_db = treble_db + delta_db

    print(f"Original LUFS: {current_loudness:.2f} | Delta applied: {delta_db:+.2f} dB")
    print(f"New EQ -> Bass: {adjusted_bass_db:.2f}, Mid: {adjusted_mid_db:.2f}, Treble: {adjusted_treble_db:.2f}")

    log_file = "LOG_LUFs.txt"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"Original: {current_loudness:.2f} LUFS | Delta: {delta_db:+.2f} dB | {audio_path}\n")
    
    # 2. Design crossover filters (2nd order Butterworth)
    bass_freq = 170 #250.0    # Adjust to target your specific bass threshold
    treble_freq = 4000.0 # Adjust for high-end sparkle
    
    sos_bass = butter(2, bass_freq, btype='low', fs=fs, output='sos')
    sos_mid = butter(2, [bass_freq, treble_freq], btype='bandpass', fs=fs, output='sos')
    sos_treble = butter(2, treble_freq, btype='high', fs=fs, output='sos')
    
    # 3. Apply zero-phase filtering (axis=0 keeps stereo channels intact)
    print("Applying EQ filtering...")

    # sosfiltfilt applies the filter forward and backward, creating a 4th-order Linkwitz-Riley response
    bass_sig = sosfiltfilt(sos_bass, data, axis=0)
    mid_sig = sosfiltfilt(sos_mid, data, axis=0)
    treble_sig = sosfiltfilt(sos_treble, data, axis=0)

    if playlist_type == "CORE" or playlist_type == "SUMMER":
        decorr_type = DecorrelationType.ALLPASS
        beta_init = 0.40 # >> V5 | V6: 0.07-0.10 IF NEED BE
        stereo_widener = StereoWidenerBroadband(treble_sig, fs, decorr_type, beta_init)
        treble_sig = stereo_widener.process()
 
        # NOT_SURE_IF_THIS_BRINGS_ANYTHING_EXTRA_SINCE_EQ_ALREADY
        beta_init = 0.20 # >> V5 | V6: 0.07-0.10 IF NEED BE
        stereo_widener = StereoWidenerBroadband(mid_sig, fs, decorr_type, beta_init)
        mid_sig = stereo_widener.process()
    
    # 4. Convert dB adjustments to linear gain multipliers
    gain_bass = 10 ** (bass_db / 20)
    gain_mid = 10 ** (mid_db / 20)
    gain_treble = 10 ** (treble_db / 20)
    
    # 5. Mix the adjusted bands back together
    eq_data = (bass_sig * gain_bass) + (mid_sig * gain_mid) + (treble_sig * gain_treble)

    # 6. Prevent clipping
    # We target 0.99 (-0.1 dBFS) to safely prevent intersample peaking
    target_max = 0.99
    max_val = np.max(np.abs(eq_data))

    if max_val > target_max:
        scale_factor = target_max / max_val
        eq_data = eq_data * scale_factor

        reduction_db = 20 * np.log10(scale_factor)
        print(f"Auto-normalized to prevent clipping (reduced by {abs(reduction_db):.2f} dB)")
        with open("LOG_AUTO_NORMALs.txt", "a", encoding="utf-8") as f:
            f.write(f"Reduced by {abs(reduction_db):.2f} dB (Peak was {max_val:.2f}): {audio_path}\n")

    # 2. Measure the current LUFS
    meter = pyln.Meter(fs)
    current_loudness = meter.integrated_loudness(eq_data)
    normalized_eq_data = pyln.normalize.loudness(eq_data, current_loudness, target_lufs)
    delta_db = target_lufs - current_loudness
    print(f"delta_db: {abs(delta_db):.2f} dB")
    
    audio_length_seconds = len(data) / fs
    return normalized_eq_data, fs, audio_length_seconds
#    return eq_data, fs, audio_length_seconds

# >>> SAVE OUTPUT TO FILE infinite.quantum: https://aistudio.google.com/prompts/1ecQwH8X1aWJp8nBW1EQUZYtaKcJRC_AZ

def ROG_Theta_71_SUNO_load_and_EQ(playlist_type, audio_path, target_lufs=-13.0, bass_db=0.0, mid_db=0.0, treble_db=0.0):
    # 1. Read the audio
    data, fs = sf.read(audio_path)
    if data.ndim == 1:
        data = np.expand_dims(data, axis=1)
        
    # 2. Measure the current LUFS
    meter = pyln.Meter(fs)
    current_loudness = meter.integrated_loudness(data)

    # This finds the volume variance and normalizes it.
    delta_db = target_lufs - current_loudness

    # Adjust your predefined EQ values with the delta
    adjusted_bass_db = bass_db + delta_db
    adjusted_mid_db = mid_db + delta_db
    adjusted_treble_db = treble_db + delta_db

    print(f"Original LUFS: {current_loudness:.2f} | Delta applied: {delta_db:+.2f} dB")
    print(f"New EQ -> Bass: {adjusted_bass_db:.2f}, Mid: {adjusted_mid_db:.2f}, Treble: {adjusted_treble_db:.2f}")

    log_file = "LOG_LUFs.txt"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"Original: {current_loudness:.2f} LUFS | Delta: {delta_db:+.2f} dB | {audio_path}\n")

    # 2. Design crossover filters (2nd order Butterworth)
    bass_freq = 170 #250.0    # Adjust to target your specific bass threshold
    treble_freq = 4000.0 # Adjust for high-end sparkle
    
    sos_bass = butter(2, bass_freq, btype='low', fs=fs, output='sos')
    sos_mid = butter(2, [bass_freq, treble_freq], btype='bandpass', fs=fs, output='sos')
    sos_treble = butter(2, treble_freq, btype='high', fs=fs, output='sos')
    
    print("Applying EQ filtering...")
    # 3. Apply zero-phase filtering (axis=0 keeps stereo channels intact)
    # sosfiltfilt applies the filter forward and backward, creating a 4th-order Linkwitz-Riley response
    bass_sig = sosfiltfilt(sos_bass, data, axis=0)
    mid_sig = sosfiltfilt(sos_mid, data, axis=0)
    treble_sig = sosfiltfilt(sos_treble, data, axis=0)

    # 4. Convert dB adjustments to linear gain multipliers
    gain_bass   = 10 ** (bass_db / 20)
    gain_mid    = 10 ** (mid_db / 20)
    gain_treble = 10 ** (treble_db / 20)

    eq_data = (bass_sig * gain_bass) + (mid_sig * gain_mid) + (treble_sig * gain_treble)

    if 1: #playlist_type == "CORE" or playlist_type == "SUMMER":
        decorr_type = DecorrelationType.ALLPASS
        #beta_init = 0.50 # >> V5 | V6: 0.07-0.10 IF NEED BE
        beta_init = 0.15
        stereo_widener = StereoWidenerBroadband(treble_sig, fs, decorr_type, beta_init)
        treble_sig = stereo_widener.process()
 
        # 2026-11-22: added 0.20 was before 0.15
        beta_init = 0.20 # >> V5 | V6: 0.07-0.10 IF NEED BE
        stereo_widener = StereoWidenerBroadband(mid_sig, fs, decorr_type, beta_init)
        mid_sig = stereo_widener.process()
    
    # 5. Mix the adjusted bands back together
    eq_data_stereo_widener = (bass_sig * gain_bass) + (mid_sig * gain_mid) + (treble_sig * gain_treble)
    
    # 6. Prevent clipping (BUG FIX: Check and scale BOTH arrays)
    # We target 0.99 (-0.1 dBFS) to safely prevent intersample peaking
    target_max = 0.99 
    
    max_val_standard = np.max(np.abs(eq_data))
    max_val_widened = np.max(np.abs(eq_data_stereo_widener))
    global_max = max(max_val_standard, max_val_widened) # Find highest peak across everything

    if global_max > target_max:
        scale_factor = target_max / global_max
        # Apply the reduction to both sets of audio!
        eq_data = eq_data * scale_factor
        eq_data_stereo_widener = eq_data_stereo_widener * scale_factor
        
        reduction_db = 20 * np.log10(scale_factor)
        print(f"Auto-normalized to prevent clipping (reduced by {abs(reduction_db):.2f} dB)")
        with open("LOG_AUTO_NORMALs.txt", "a", encoding="utf-8") as f:
            f.write(f"Reduced by {abs(reduction_db):.2f} dB (Peak was {global_max:.2f}): {audio_path}\n")

    # 3. Build the 8-channel array
    # sounddevice expects float32 arrays natively, which is great!
    padded_audio = np.zeros((eq_data.shape[0], 8), dtype=np.float32)
  
    left  = eq_data[:, 0]
    right = eq_data[:, 1]
    mono = (left + right) * 0.5

    left_surround  = eq_data_stereo_widener[:, 0]
    right_surround = eq_data_stereo_widener[:, 1]

    # Generate the filter coefficients for 120Hz at whatever the sample rate is (e.g., 48000)
    mono_for_sub = (left + right) * 0.5
    b, a = create_lowpass_filter(cutoff=140.0, fs=fs, order=4)

    # Apply the filter mathematically to the mono signal
    lfe_filtered = lfilter(b, a, mono_for_sub)
    
    # Map to 7.1 Standard Windows Layout
    padded_audio[:, 0] = left   	# Front Left
    padded_audio[:, 1] = right  	# Front Right

    padded_audio[:, 2] = mono   	# Center
    padded_audio[:, 3] = lfe_filtered   # Subwoofer (LFE)

    padded_audio[:, 4] = left_surround 	# Rear Left
    padded_audio[:, 5] = right_surround	# Rear Right

    padded_audio[:, 6] = left   	# Side Left
    padded_audio[:, 7] = right  	# Side Right
    
    # Return the array, the sample rate, and the length of the audio in seconds
    audio_length_seconds = len(padded_audio) / fs
    return padded_audio, fs, audio_length_seconds

class AudioMasterClock:
    def __init__(self, audio_data, sample_rate):
        self.audio_data = np.ascontiguousarray(audio_data, dtype=np.float32)
        self.sample_rate = sample_rate
        self.frames_played = 0
        self.anchor = None

    def callback(self, outdata, frames, time_info, status):
        start_idx = self.frames_played
        end_idx = start_idx + frames
        chunk = self.audio_data[start_idx:end_idx]

        # Record exact sample hitting the DAC at outputBufferDacTime
        self.anchor = (start_idx, time_info.outputBufferDacTime)

        if len(chunk) < frames:
            outdata[:len(chunk)] = chunk
            outdata[len(chunk):] = 0
            self.frames_played += len(chunk)
            raise sd.CallbackStop()
        else:
            outdata[:] = chunk
            self.frames_played += frames

    def get_dac_time(self, stream):
        if self.anchor is None:
            return 0.0

        # Exact smooth song time currently hitting the DAC
        anchor_sample, anchor_dac_time = self.anchor
        #print(f"{(stream.time - anchor_dac_time)}")
        return (anchor_sample / self.sample_rate) + (stream.time - anchor_dac_time)

#______________________________________________________________________________________________________
#___RATING_____________________________

import os
import json
import shutil
import tempfile
import threading
from datetime import datetime

class SongRatingManager:
    def __init__(self, filepath=None):
        """
        Initializes the manager and loads ratings into memory once.
        Defaults to song_ratings.json next to this script file.
        """
        if filepath is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            filepath = os.path.join(base_dir, "song_ratings.json")

        self.filepath = os.path.abspath(filepath)
        self.backup_path = f"{self.filepath}.bak"
        self._lock = threading.Lock()
        self.ratings = self._load_ratings()

    def _read_json_file(self, path):
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
        return data

    def _load_ratings(self):
        """
        Loads ratings safely. Never silently wipes a corrupted file.
        """
        if not os.path.exists(self.filepath):
            # If main file is missing but backup exists, recover from backup
            if os.path.exists(self.backup_path):
                print(f"[RatingManager] Main file missing; recovering from backup: {self.backup_path}")
                return self._read_json_file(self.backup_path)
            return {}

        try:
            return self._read_json_file(self.filepath)
        except (json.JSONDecodeError, ValueError) as exc:
            # Preserve the corrupted file so nothing is lost
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            corrupt_copy = f"{self.filepath}.corrupt_{timestamp}"
            try:
                shutil.copy2(self.filepath, corrupt_copy)
                print(f"[RatingManager] WARNING: Corrupted file saved to {corrupt_copy} ({exc})")
            except OSError as copy_err:
                print(f"[RatingManager] WARNING: Failed to copy corrupted file: {copy_err}")

            # Try recovering from backup instead of wiping to {}
            if os.path.exists(self.backup_path):
                try:
                    recovered = self._read_json_file(self.backup_path)
                    print(f"[RatingManager] Recovered {len(recovered)} ratings from {self.backup_path}")
                    return recovered
                except Exception as bak_err:
                    print(f"[RatingManager] Backup recovery failed: {bak_err}")

            raise RuntimeError(
                f"Refusing to overwrite corrupted ratings file: {self.filepath}. "
                f"A copy was saved at {corrupt_copy}."
            ) from exc

    def save_ratings(self):
        """
        Atomically saves the current dictionary to disk and keeps a .bak copy.
        """
        with self._lock:
            target_dir = os.path.dirname(self.filepath)
            os.makedirs(target_dir, exist_ok=True)

            # 1. Update .bak from the existing valid file before replacing it
            if os.path.exists(self.filepath) and os.path.getsize(self.filepath) > 0:
                try:
                    shutil.copy2(self.filepath, self.backup_path)
                except OSError as exc:
                    print(f"[RatingManager] Warning: could not update backup: {exc}")

            # 2. Write new JSON to a temp file in the SAME directory
            fd, tmp_path = tempfile.mkstemp(
                dir=target_dir,
                prefix=".song_ratings_",
                suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                    json.dump(self.ratings, tmp_file, indent=4, ensure_ascii=False)
                    tmp_file.flush()
                    os.fsync(tmp_file.fileno())

                # 3. Atomically replace target (retry briefly if Windows AV/indexer holds a lock)
                for attempt in range(5):
                    try:
                        os.replace(tmp_path, self.filepath)
                        break
                    except PermissionError:
                        if attempt == 4:
                            raise
                        time.sleep(0.02)
            except Exception:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                raise

    def change_song_rating(self, audio_path, delta):
        """
        Changes the song's rating by delta (+1 or -1) and saves atomically.
        """
        song_key = os.path.basename(audio_path)

        with self._lock:
            current_score = self.ratings.get(song_key, 0)
            new_score = current_score + delta
            self.ratings[song_key] = new_score

        self.save_ratings()
        print(f"Rating updated | {song_key} | New Score: {new_score} (Change: {delta})")

    def get_rating(self, audio_path):
        song_key = os.path.basename(audio_path)
        return self.ratings.get(song_key, 0)

