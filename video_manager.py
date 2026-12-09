# video_manager.py

import cv2
import random
import numpy as np

#______________________________________________________________________________________________________
#___VIDEO_______________________________

class FastVideoClip:
    """
    A drop-in replacement for MoviePy's VideoFileClip using OpenCV.
    Completely eliminates FFMPEG subprocess pipe overhead and GIL locks.
    """
    def __init__(self, filename):
        self.cap = cv2.VideoCapture(filename)
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps <= 0:
            self.fps = 24.0 # Fallback
            
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.frame_count / self.fps if self.fps > 0 else 0
        
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.size = (w, h)
        
        self.current_frame_idx = -1
        self.last_rgb_frame = None

    def get_frame(self, t):
        # Calculate which frame index we need for this specific timestamp
        target_idx = int(round(t * self.fps))

        if target_idx >= self.frame_count:
            target_idx = max(0, self.frame_count - 1)

        # OPTIMIZATION: If the main loop runs faster than the video FPS, 
        # we might query the same frame twice. Just return the cached frame instantly!
        if target_idx == self.current_frame_idx and self.last_rgb_frame is not None:
            return self.last_rgb_frame

        # If the timeline jumps backwards (e.g. video loops or changes), reset pointer
        if target_idx < self.current_frame_idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            self.current_frame_idx = target_idx - 1
        
        # Fast-forward without decoding (skips IPC/decoding overhead)
        while self.current_frame_idx < target_idx:
            success = self.cap.grab()
            if not success:
                break
            self.current_frame_idx += 1
            
        # Retrieve and decode ONLY the frame we actually need
        success, frame = self.cap.retrieve()
        if success:
            self.last_rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        elif self.last_rgb_frame is None:
            self.last_rgb_frame = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
            
        return self.last_rgb_frame

    def close(self):
        if self.cap.isOpened():
            self.cap.release()

def is_clip_alive(clip):
    """
    Return True if *clip* is a MoviePy clip that still has an open reader.
    Works with:
        - moviepy.editor.VideoFileClip (1.x)
        - moviepy.VideoFileClip (2.x)
        - any clip that has a .reader attribute
    """
    if clip is None:
        return False

    # All clip objects have a .reader attribute (or .audio.reader for audio)
    return hasattr(clip, "reader") and getattr(clip, "reader", None) is not None

def safe_close_clip(clip):
    """
    Safely closes our OpenCV wrapper or falls back to MoviePy close if mixed.
    """
    if clip is None:
        return
        
    # If it's our new OpenCV FastVideoClip
    if hasattr(clip, "cap"):
        clip.close()
        return

    # Fallback for old MoviePy objects (just in case you still use them somewhere)
    if hasattr(clip, "reader") and getattr(clip, "reader", None) is not None:
        try:
            if getattr(clip, "audio", None) is not None:
                if hasattr(clip.audio.reader, "close_proc"):
                    clip.audio.reader.close_proc()
            clip.reader.close()
            clip.close()
        except Exception as e:
            pass

def Shift_Static_Position(video_filenames, video_base_filenames_static, video_filenames_replacement_pool):
    insert_back = []
    replacement_index = 0

    print("Shift_Static_Position()")
    print(f"   len(video_filenames): {len(video_filenames)}")
    print(f"   len(video_filenames_replacement_pool): {len(video_filenames_replacement_pool)}")

    for i, each in enumerate(video_filenames):
        base_filename = each.replace("\\", "/")
        base_filename = base_filename.split("/")
        base_filename = base_filename[len(base_filename)-1]
        base_filename = base_filename.split(".mp4")
        base_filename = f"{base_filename[0]}.mp4"
        #print(f"base_filename = {base_filename}")

        # replace found static video with a fresh video from replacement_pool
        if base_filename in video_base_filenames_static:
            print(f"   STATIC FOUND: {i}: {base_filename}")
            print(f"   VALUE_BEFORE: {video_filenames[i]}")
            insert_back.append(video_filenames[i])
            video_filenames[i] = video_filenames_replacement_pool[replacement_index]
            print(f"   VALUE_AFTER: rep_idx {replacement_index} {video_filenames[i]}")
            replacement_index += 1
       
    num_entries = len(insert_back)
    print(f"   num_entries: {num_entries}")
    if num_entries >= 20:
        num_entries = 20
        print("      LIMITING TO 20")

    for i in range(num_entries-1):
        each = insert_back[i]
        print(f"{each}")
        random_idx_insert_replace = random.randint(10, 100)
        print(f"   INSERT_BACK ({i}) >> BEFORE: {video_filenames[random_idx_insert_replace]}")
        video_filenames[random_idx_insert_replace] = insert_back[i]
        print(f"   INSERT_BACK ({i}) >> AFTER: {random_idx_insert_replace}: {video_filenames[random_idx_insert_replace]}")

    return video_filenames

#______________________________________________________________________________________________________
#___PROCESS_VIDEO______________________

def process_matrix_video(matrix_code_video, current_time_matrix_code_video, position):
    # 1. Get frame
    frame_np_matrix = matrix_code_video.get_frame(current_time_matrix_code_video)
    
    # 2. Use OpenCV for scaling instead of Pygame (Multithreaded, GIL-free)
    # Note: cv2.resize expects (Width, Height). Since we haven't swapped axes yet,
    # the target is technically (1440, 250)
    resized_np = cv2.resize(frame_np_matrix, (250, 1440), interpolation=cv2.INTER_LINEAR)
    #resized_np = cv2.resize(frame_np_matrix, (250, 1440), interpolation=cv2.INTER_NEAREST)
    
# Unoptimized steps
#    # 3. Swap axes for Pygame format
#    matrix_np = np.swapaxes(resized_np, 0, 1)
#    
#    # 4. Return the raw numpy array
#    return matrix_np, position

    # 2026-10-03 OPTIMIZED APPROACH (MUCH FASTER)
    transposed_frame = cv2.transpose(resized_np)
    return transposed_frame, position

def calculate_layout_coordinates(video_w, video_h, other_video_w, actual_width, actual_height, layout_role, position=None):
    """
    Calculates scaling and dynamic coordinates across different screen resolutions.
    """
    scaling_factor = min(actual_width / video_w, actual_height / video_h)
    resized_w = int(video_w * scaling_factor)
    resized_h = int(video_h * scaling_factor)
    
    # Y is identically centered across all functions
    video_y = (actual_height - resized_h) // 2
    video_x = (actual_width - resized_w) // 2  # Default to center
    
    # Helper to convert your 3440x1440 absolute pixels into resolution-agnostic scaling percentages
    def scale_x(pixel_offset_at_3440):
        return int(actual_width * (pixel_offset_at_3440 / 3440.0))

    if layout_role == "left_square":
        if video_w in (1120, 1122) and other_video_w in (1120, 1122):
            video_x = scale_x(275)
        # Other conditions (1504, or 1120/832) safely default to centered.

    elif layout_role == "right_square":
        if other_video_w in (1120, 1122) and video_w in (1120, 1122):
            video_x = (actual_width - resized_w) - scale_x(275)
        elif video_w == 1120 or video_w == 1122:
            video_x = (actual_width - resized_w) # flush right

    elif layout_role == "vertical_triune":
        if position == 22:   
            video_x = scale_x(190)
        elif position == 33:
            if video_w == 832: video_x = (actual_width - resized_w) - scale_x(190)
            elif video_w == 928: video_x = (actual_width - resized_w) - scale_x(40)
            elif video_w == 960: video_x = (actual_width - resized_w) + scale_x(90)
        elif position == 44: 
            video_x = scale_x(30)
        elif position == 55:
            if video_w == 832: video_x = (actual_width - resized_w) - scale_x(190)
            elif video_w == 928: video_x = (actual_width - resized_w) - scale_x(20)
            elif video_w == 960: video_x = (actual_width - resized_w) + scale_x(90)
        elif position == 66: 
            video_x = scale_x(-85)
        elif position == 77:
            if video_w == 832: video_x = (actual_width - resized_w) - scale_x(190)
            elif video_w == 928: video_x = (actual_width - resized_w) - scale_x(20)
            elif video_w == 960: video_x = (actual_width - resized_w) + scale_x(90)

    return video_x, video_y, resized_w, resized_h

def get_glitch_thresholds(layout_role, video_w):
    """
    Returns (intensity, max_rand_1, max_rand_2) based on the original function specs.
    """
    if layout_role == "left_square" and video_w == 2560:
        return random.randint(1, 3), 9, 12
    elif layout_role in ["left_square", "right_square"]:
        return random.randint(1, 2), 12, 14
    else:  # vertical_triune
        return random.randint(1, 2), 15, 17

def apply_glitch_logic(frame, glitch_func, intensity, rand_inject_val):
    """
    Replaces the 15+ lines of identical glitch conditionals.
    """
    if rand_inject_val == 0:
        return glitch_func(frame, intensity)
    elif rand_inject_val == 1:
        return glitch_func(frame, intensity, color_offset=True)
    elif rand_inject_val == 2:
        return glitch_func(frame, intensity)
    elif rand_inject_val == 3:
        return glitch_func(frame, intensity, color_offset=True, scan_lines=True)
    elif rand_inject_val == 4:
        frame = glitch_func(frame, intensity)
        return glitch_func(frame, intensity * 0.8)
    elif rand_inject_val == 5:
        return glitch_func(frame, 1, scan_lines=True)
    return frame

def process_video_unified(video, current_time, actual_width, actual_height, layout_role, 
                          other_video_w=None, position=None, inject_glitch=0, 
                          glitch_type="vertical", glitch_func=None):

    # NOTE ON "OBS": some old naming convention when stuff was recorder via OBS
    # and pixelation seemed to "vanish into thin air", thus compensation.
    ENABLE_OBS_MODE_EFFECT = 1

    video_w, video_h = video.size
    
    # 1. Scalable coordinates calculation
    video_x, video_y, resized_w, resized_h = calculate_layout_coordinates(
        video_w, video_h, other_video_w, actual_width, actual_height, layout_role, position
    )
    video_x_orig, video_y_orig = video_x, video_y

    frame_np = video.get_frame(current_time)

    # 2. X/Y Shake Displacement
    if random.randint(0, 10) == 5: video_x += random.randint(2, 5)
    if random.randint(0, 10) == 5: video_y += random.randint(2, 5)

    # 3. Shift Configuration
    random_shift_activate = random.randint(0, 6) if ENABLE_OBS_MODE_EFFECT == 1 else random.randint(0, 3)
    if random_shift_activate == 1:
        shift = random.randint(10, 20) if ENABLE_OBS_MODE_EFFECT == 1 else random.randint(5, 7)
    else:
        shift = 5 if ENABLE_OBS_MODE_EFFECT == 1 else 3

    # 4. Color Aberration (Shared perfectly across all scripts)
    if random.randint(0, 1) == 1:
        if random.randint(0, 1) == 0:
            aberrated = np.empty_like(frame_np)
            aberrated[:, :, 1] = frame_np[:, :, 1]
            aberrated[:, shift:, 0] = frame_np[:, :-shift, 0]
            aberrated[:, :shift, 0] = frame_np[:, -shift:, 0]
            aberrated[:, :-shift, 2] = frame_np[:, shift:, 2]
            aberrated[:, -shift:, 2] = frame_np[:, :shift, 2]

            if random.randint(0, 4) == 0:
                frame_np = cv2.addWeighted(frame_np, 0.4, aberrated, 0.6, 0)
            else:
                val_1, val_2 = random.uniform(0.3, 0.8), random.uniform(0.3, 0.8)
                total = val_1 + val_2
                frame_np = cv2.addWeighted(frame_np, val_1 / total, aberrated, val_2 / total, 0)
    else:
        # 5. Horizontal Glitch Injection
        if inject_glitch == 1 and glitch_type == "horizontal" and glitch_func:
            intensity, max1, max2 = get_glitch_thresholds(layout_role, video_w)
            inject_rand = random.randint(0, max1) if random.randint(0, 1) == 0 else random.randint(0, max2)
            frame_np = apply_glitch_logic(frame_np, glitch_func, intensity, inject_rand)

    # 6. Pixelation Effect
    if random.randint(0, 2) == 0:
        pixelation_active = random.randint(0, 6)
        if pixelation_active in (1, 2):
            block_size = 16 if pixelation_active == 1 else 8
            height, width = frame_np.shape[:2]
            downsampled = cv2.resize(frame_np, (max(1, width // block_size), max(1, height // block_size)), interpolation=cv2.INTER_AREA)
            pixelated = cv2.resize(downsampled, (width, height), interpolation=cv2.INTER_NEAREST)
            frame_np = cv2.addWeighted(frame_np, 0.4, pixelated, 0.6, 0)

    # 7. Heavy Matrix Swap
    #frame_np = np.swapaxes(frame_np, 0, 1)

    # 2026-10-03 OPTIMIZED APPROACH (MUCH FASTER)
    transposed_frame = cv2.transpose(frame_np)
    frame_np = transposed_frame

    # 8. Vertical Glitch Injection
    if inject_glitch == 1 and glitch_type == "vertical" and glitch_func:
        intensity, max1, max2 = get_glitch_thresholds(layout_role, video_w)
        inject_rand = random.randint(0, max1) if random.randint(0, 1) == 0 else random.randint(0, max2)
        frame_np = apply_glitch_logic(frame_np, glitch_func, intensity, inject_rand)

    # 9. Resize & Return
    if layout_role == "left_square" and video_w == 2560:
        return frame_np, (video_x, video_y), (resized_w, resized_h)

#    resized_np = cv2.resize(frame_np, (resized_h, resized_w), interpolation=cv2.INTER_LANCZOS4) #SLOW
#    resized_np = cv2.resize(frame_np, (resized_h, resized_w), interpolation=cv2.INTER_NEAREST)  #FAST
#    resized_np = cv2.resize(frame_np, (resized_h, resized_w), interpolation=cv2.INTER_LINEAR)    #MEDIUM
#    return resized_np, (video_x, video_y), (resized_w, resized_h)
    return frame_np, (video_x, video_y), (resized_w, resized_h)

# Part of 2026-10-03 OPTIMIZED APPROACH
cv2.setNumThreads(0)
resize_frame_arr_buffer_cache = {}
def resize_frame_arr(frame_np, position, dimensions, buffer):
    resized_w, resized_h = dimensions
    cv2.resize(frame_np, (resized_h, resized_w), dst=buffer, interpolation=cv2.INTER_LINEAR)
    return buffer, position, dimensions
