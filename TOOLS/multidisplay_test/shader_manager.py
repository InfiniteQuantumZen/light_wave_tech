# shader_manager.py

import os
import sys
import json
import uuid
import math
import numpy as np
import pygame
import datetime
import moderngl
import cv2
from scipy.io import wavfile

from pathlib import Path
import random

def load_shadertoy(ctx, filepath):
    """
    Loads a Shadertoy fragment shader from a file and wraps it in a 
    ModernGL program alongside a basic full-screen quad vertex shader.
    """
    if not os.path.exists(filepath):
        print(f"Error: Shader file '{filepath}' not found.")
        sys.exit(1)
        
    print(f"   load_shadertoy(): {filepath}")
    with open(filepath, "r", encoding='utf-8') as f:
        shadertoy_code = f.read()

    # A simple vertex shader that just passes screen-space coordinates
    vertex_shader = """
        #version 330
        in vec2 in_position;
        void main() {
            gl_Position = vec4(in_position, 0.0, 1.0);
        }
    """

    # We wrap the Shadertoy code, providing the uniforms it expects (iTime, iResolution)
    # and a main() function that calls Shadertoy's mainImage().
    fragment_shader = """
        #version 330
        out vec4 FragColor;
        
        uniform vec3 iResolution;
        uniform float iStartTime; // effect start time
        uniform float iEndTime;   // effect end time
        uniform float iTime;
        uniform vec4 iDate;
        uniform int iFrame;

        uniform float iMusicSync0;
        uniform float iMusicSync1;
        uniform float iMusicSync2;

        uniform sampler2D iChannel0;
        uniform sampler2D iChannel1;
        uniform sampler2D iChannel2;
        uniform sampler2D iChannel3;

        uniform vec3 iChannelResolution[4];

        // Amplitudes for the 3 frequencies (Bass, Snare, Hihat)
        uniform vec3 u_amp_top;
        uniform vec3 u_amp_bottom;

        // --- INJECTED SHADERTOY CODE START ---
        // SHADERTOY_CODE_HERE
        // --- INJECTED SHADERTOY CODE END ---

        void main() {
            // gl_FragCoord provides the pixel coordinates exactly as Shadertoy expects
            mainImage(FragColor, gl_FragCoord.xy);
        }
    """.replace("// SHADERTOY_CODE_HERE", shadertoy_code)

    prog = ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)

    # 4 corners of a full screen quad (X, Y) using a Triangle Strip
    vertices = np.array([
        -1.0,  1.0,  # Top-left
        -1.0, -1.0,  # Bottom-left
         1.0,  1.0,  # Top-right
         1.0, -1.0,  # Bottom-right
    ], dtype='f4')

    vbo = ctx.buffer(vertices)
    # No index buffer needed for a simple TRIANGLE_STRIP quad
    vao = ctx.vertex_array(prog, [(vbo, '2f', 'in_position')])
    
    return prog, vao

class Texture:
    def __init__(self, ctx: moderngl.Context, filepath: str):
        print("Texture.__init__():")
        self.impl = None
        self.last_update_time = -1.0  # Guard against multiple updates per frame

        # Determine and instantiate the correct texture wrapper
        if ".jpg" in filepath or ".png" in filepath:
            self.impl = ImageTexture(ctx, filepath)

        # Retrieve the underlying ModernGL texture
        if self.impl:
            self.texture = self.impl.get()
        else:
            self.texture = None

    def get(self):
        print("Texture.get():")
        # Return the raw ModernGL texture directly
        return self.texture

    def release(self):
        # Delegate release to the implementation for cleanups
        if self.impl:
            self.impl.release()
        elif self.texture:
            try:
                print("      releasing Texture")
                self.texture.release()
            except Exception as e:
                print(f"Error releasing Texture: {e}")

    def use(self, location):
        if self.impl:
            self.impl.use(location)
        elif self.texture:
            self.texture.use(location)

    def update(self, current_time=0.0):
        """
        Polymorphically routes update parameters based on the implementation type.
        """
        if current_time == self.last_update_time:
            return  # Already updated during this frame step!
        self.last_update_time = current_time

        if self.impl and hasattr(self.impl, 'update'):
            self.impl.update()

class ImageTexture:
    def __init__(self, ctx: moderngl.Context, filepath: str):
        self.ctx = ctx
        self.filepath = filepath
        # Properly assign the returned ModernGL texture from the loader
        self.texture = self._load_texture()

    def _load_texture(self):
        print("ImageTexture._load_texture():")
        if ".jpg" in self.filepath or ".png" in self.filepath:
            print("   JPG/PNG")
            if "RGBAnoise_small_64x64" in self.filepath:
                print("   create_rgba_noise_texture(64x64) small")
                return self._create_rgba_noise_texture(size=64)
            elif "RGBAnoise_medium_256x256" in self.filepath:
                print("   create_rgba_noise_texture(256x256) medium")
                return self._create_rgba_noise_texture(size=256)
            elif "RGBAnoise_large_512x512" in self.filepath:
                print("   create_rgba_noise_texture(512x512) large")
                return self._create_rgba_noise_texture(size=512)
            elif "RGBAnoise_extra_large_1024x1024" in self.filepath:
                print("   create_rgba_noise_texture(1024x1024) extra_large")
                return self._create_rgba_noise_texture(size=1024)
            else:
                print("   load_static_image_texture()")
                return self._load_static_image_texture()
        return None

    def _create_rgba_noise_texture(self, size=256):
        """
        Generates a perfect Shadertoy-style RGBA noise texture on the fly.
        No image files required!
        """
        # Generate an array of shape (width, height, 4 channels)
        # filled with random integers from 0 to 255 (Uniform White Noise)
        noise_data = np.random.randint(0, 256, (size, size, 4), dtype=np.uint8)
    
        # Push it directly into a ModernGL texture
        texture = self.ctx.texture((size, size), 4, noise_data.tobytes())
        texture.repeat_x = True
        texture.repeat_y = True
    
        # Shadertoy usually applies linear filtering (slight blurring when zoomed in) 
        # Change to (moderngl.NEAREST, moderngl.NEAREST) if you want sharp pixelated noise
        texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
    
        return texture

    def _load_static_image_texture(self):
        """
        Loads a static image into a ModernGL texture using Pygame.
        """
        img = pygame.image.load(self.filepath).convert_alpha()
        # OpenGL expects the Y-axis to start at the bottom, so we flip it
        img = pygame.transform.flip(img, False, True)

        # Fix Pygame deprecation warning
        try:
            img_bytes = pygame.image.tobytes(img, "RGBA")
        except AttributeError:
            img_bytes = pygame.image.tostring(img, "RGBA")

        texture = self.ctx.texture(img.get_size(), 4, img_bytes)
        texture.repeat_x = True
        texture.repeat_y = True
        return texture

    def get(self):
        print("ImageTexture.get():")
        return self.texture

    def release(self):
        try:
            if self.texture:
                print(f"      releasing ImageTexture")
                self.texture.release()
        except Exception as e:
            print(f"Error releasing ImageTexture: {e}")

    def use(self, location):
        if self.texture:
            self.texture.use(location)

class PingPongBuffer:
    """
    Manages double-buffering (read/write FBOs) required for Shadertoy Buffer A/B/C/D.
    """
    def __init__(self, ctx: moderngl.Context, width: int, height: int):
        self.ctx = ctx
        
        # 32-bit floating point textures are standard for Shader buffers to prevent data loss
        self.tex_read = ctx.texture((width, height), 4, dtype='f4')
        self.tex_write = ctx.texture((width, height), 4, dtype='f4')
        
        # Linear filtering is standard for Shadertoy
        self.tex_read.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.tex_write.filter = (moderngl.LINEAR, moderngl.LINEAR)
        
        # Create Framebuffers attached to the textures
        self.fbo_read = ctx.framebuffer(color_attachments=[self.tex_read])
        self.fbo_write = ctx.framebuffer(color_attachments=[self.tex_write])

        # Clear them to black initially
        self.fbo_read.clear(0.0, 0.0, 0.0, 0.0)
        self.fbo_write.clear(0.0, 0.0, 0.0, 0.0)

    def swap(self):
        # Swap read/write identities
        self.tex_read, self.tex_write = self.tex_write, self.tex_read
        self.fbo_read, self.fbo_write = self.fbo_write, self.fbo_read

    def release(self):
        try:
            self.tex_read.release()
            self.tex_write.release()
            self.fbo_read.release()
            self.fbo_write.release()
        except Exception as e:
            print(f"Error releasing PingPongBuffer: {e}")

class ShaderCache:
    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.shader_programs: dict[str, tuple[moderngl.Program, moderngl.VertexArray]] = {}
        self.texture_cache: dict[str, Texture] = {}

    def get_or_load_shader(self, filepath: str) -> tuple[moderngl.Program, moderngl.VertexArray]:
        if filepath in self.shader_programs:
            print(f"  [Cache Hit] Shader: {filepath}")
            return self.shader_programs[filepath]
        else:
            print(f"  [Cache Miss] Loading Shader: {filepath}")
            try:
                program, vao = load_shadertoy(self.ctx, filepath)
                self.shader_programs[filepath] = (program, vao)
                return program, vao
            except Exception as e:
                print(f"Error loading shader {filepath}: {e}")
                raise # Re-raise to be handled by calling code

    def get_or_load_texture(self, filepath: str | None) -> Texture | None:
        if filepath is None:
            return None
        if filepath in self.texture_cache:
            print(f"  [Cache Hit] Texture: {filepath}")
            return self.texture_cache[filepath]
        print(f"  [Cache Miss] Loading Texture: {filepath}")
        try:
            texture = Texture(self.ctx, filepath)
            self.texture_cache[filepath] = texture
            return texture
        except Exception as e:
            print(f"Error loading texture {filepath}: {e}")
            raise # Re-raise to be handled by calling code

    def release_all(self):
        print("Releasing all cached shader programs and textures...")
        for program, vao in self.shader_programs.values():
            try:
                program.release()
                # VAOs might not need explicit release depending on framework/driver
                vao.release()
            except Exception as e:
                print(f"Error releasing shader program resource: {e}")
        self.shader_programs.clear()

        for texture in self.texture_cache.values():
            try:
                texture.release()
            except Exception as e:
                print(f"Error releasing texture resource: {e}")
        self.texture_cache.clear()
        print("Cache release complete.")

class ShaderTimelineManager:
    def __init__(self, ctx: moderngl.Context, width: int, height: int, timeline_filepath: str, shader_cache: ShaderCache):
        self.ctx = ctx
        self.width = width
        self.height = height
        self.shader_cache = shader_cache
        self.timeline_data: list[dict] = []

        # This will hold pre-compiled and fully-resolved dictionaries ready for rendering
        self.resolved_effects: list[dict] = []

        # Load file config and perform upfront resource caching
        self._load_timeline_config(timeline_filepath)
        self._pre_load_and_compile_resources()

    def _load_timeline_config(self, filepath: str):
        try:
            with open(filepath, 'r') as f:
                content = f.read()
                data = json.loads(content) # Use loads() instead of load()
            self.timeline_data = data.get('timeline', [])
            print(f"Loaded {len(self.timeline_data)} effects from timeline config.")
        except FileNotFoundError:
            print(f"Error: Timeline config file not found at {filepath}")
            self.timeline_data = []
        except json.JSONDecodeError as e:
            print(f"\n❌ JSON SYNTAX ERROR in {filepath}")
            print(f"Reason: {e.msg}")
            print(f"Location: Line {e.lineno}, Column {e.colno}\n")
            
            # Extract and print the exact line where the error happened!
            lines = content.splitlines()
            if 0 < e.lineno <= len(lines):
                error_line = lines[e.lineno - 1]
                # Print the line
                print(f"{e.lineno:04d} | {error_line}")
                # Print an arrow pointing right at the error column
                pointer_padding = " " * (7 + e.colno - 1) # 7 spaces for "0000 | "
                print(f"{pointer_padding}^--- HERE")
            print()
            self.timeline_data = []
        except Exception as e:
            print(f"An error occurred loading timeline config {filepath}: {e}")
            self.timeline_data = []

    def _get_iDate(self):
        # Get the current local date and time
        now = datetime.datetime.now()
    
        year = float(now.year)
        month = float(now.month)
        day = float(now.day)
    
        # Calculate seconds since midnight including microseconds
        seconds_since_midnight = (
            (now.hour * 3600) + 
            (now.minute * 60) + 
            now.second + 
            (now.microsecond / 1_000_000.0)
        )
    
        # Return as a tuple of 4 floats (which represents a vec4)
        return (year, month, day, seconds_since_midnight)

    def get_active_shader_state(self, current_time: float):
        if not self.resolved_effects:
            return None, 0.0, True

        timeline_end = max(
            ev["data"]["effect_start_time"] + ev["data"]["effect_duration"]
            for ev in self.resolved_effects
        )
        if current_time >= timeline_end:
            return None, 0.0, True

        for ev in self.resolved_effects:
            data = ev["data"]
            start = data["effect_start_time"]
            end = start + data["effect_duration"]
            if start <= current_time < end:
                return data["name"], (current_time - start), False

        return None, 0.0, False

    def _pre_load_and_compile_resources(self):
        """
        Loops through the entire timeline configuration upfront. Compiles all shaders, 
        initializes all textures, and registers them into the cache before playback begins.
        """
        print("\n--- Starting Upfront Resource Pre-Loading & Compilation ---")

        for effect_data in self.timeline_data:
            shader_file = effect_data['shader_effect_file']
            start_time = effect_data.get('effect_start_time', 0.0)
            
            try:
                # 1. Fetch/Compile shader program and full screen quad VAO
                program, vao = self.shader_cache.get_or_load_shader(shader_file)

                # --- NEW: Check for Buffer A ---
                buffer_a_file = shader_file.replace('.txt', '_bufA.txt')
                prog_A, vao_A, ping_pong = None, None, None

                # Initialize a dictionary to store unique buffers if it doesn't exist
                if not hasattr(self, 'shared_ping_pongs'):
                    self.shared_ping_pongs = {}

                if os.path.exists(buffer_a_file):
                    print(f"   [Detected Buffer A] for {shader_file}")
                    prog_A, vao_A = self.shader_cache.get_or_load_shader(buffer_a_file)

                    #ping_pong = PingPongBuffer(self.ctx, self.width, self.height) << vram ballooning to 12gigs fixed now
                    # --- NEW: Check if this specific shader already has a PingPong Buffer! ---
                    if buffer_a_file not in self.shared_ping_pongs:
                        self.shared_ping_pongs[buffer_a_file] = PingPongBuffer(self.ctx, self.width, self.height)

                    # Fetch the shared buffer instead of creating a new one
                    ping_pong = self.shared_ping_pongs[buffer_a_file]
                    
                    if 'iResolution' in prog_A:
                        prog_A['iResolution'].value = (self.width, self.height, 1.0)
                    for i in range(4):
                        if f'iChannel{i}' in prog_A:
                            prog_A[f'iChannel{i}'].value = i

                # 2. Set static uniforms (only needs to be done once at startup!)
                if 'iResolution' in program:
                    program['iResolution'].value = (self.width, self.height, 1.0)

                # Assuming iChannel0, iChannel1, iChannel2, iChannel3, for textures 0, 1, 2, 3                
                for i in range(4):
                    channel_name = f'iChannel{i}'
                    if channel_name in program:
                        program[channel_name].value = i  # Maps to texture unit index i

                # 3. Pre-load matching textures (material 1-4)
                textures = []
                for channel_key in ['material_1', 'material_2', 'material_3', 'material_4']:
                    tex_path = effect_data.get(channel_key)
                    if tex_path:
                        tex_obj = self.shader_cache.get_or_load_texture(tex_path)
                        textures.append(tex_obj)
                    else:
                        textures.append(None)

                # 4. Pack resolved pointers together for zero-latency lookups during updates
                self.resolved_effects.append({
                    'data': effect_data,
                    'program': program,
                    'vao': vao,
                    'prog_A': prog_A,         
                    'vao_A': vao_A,           
                    'ping_pong': ping_pong,   
                    'textures': textures,
                    'iFrame': 0, # Track local frames for the effect
                })

            except Exception as e:
                print(f"Critical error pre-loading config item '{effect_data.get('name')}': {e}")
        print("--- Pre-Loading Complete ---\n")

    def update(self, current_time: float, audio_amp_top: tuple, audio_amp_bottom: tuple, audio_sync_data: dict):
        """
        Executes frame updates. It checks timing on pre-loaded resources,
        binds dynamic parameters, and triggers the active effects.
        """
        # Replicates your testbed's timeline scanning
        for effect in self.resolved_effects:
            effect_data = effect['data']
            start_time = effect_data['effect_start_time']
            duration = effect_data['effect_duration']
            end_time = start_time + duration

            # Match the testbed timing check logic
            if start_time <= current_time <= end_time:
                
                print(f"Current Time = {current_time:.2f}/{end_time}: Effect '{effect_data['name']}'")
               
                self.render_effect(
                    effect, current_time, start_time, end_time,
                    audio_amp_top, audio_amp_bottom, audio_sync_data
                )
                
                # Optional: break if you only want ONE active timeline shader running at a time.
                # Remove this break if you want to support overlapping concurrent shaders.
                break

    def render_effect(self, effect: dict, current_time: float, start_time: float, end_time: float, \
                      audio_amp_top: tuple, audio_amp_bottom: tuple, audio_sync_data: dict):
        """
        Executes uniform bindings and draw operations for the active effect.
        """

        main_prog = effect['program']
        main_vao = effect['vao']
        prog_A = effect['prog_A']
        vao_A = effect['vao_A']
        ping_pong = effect['ping_pong']
        textures = effect['textures']

        # Advance the local frame counter
        iFrame = effect['iFrame']
        effect['iFrame'] += 1

        # A helper function to apply uniforms to ANY program (Main or Buffer)
        def apply_uniforms(prog):
            # --- Update the time uniform ---
            if 'iDate' in prog: prog['iDate'].value = self._get_iDate()
            if 'iTime' in prog: prog['iTime'].value = current_time
            if 'iStartTime' in prog: prog['iStartTime'].value = start_time
            if 'iEndTime' in prog: prog['iEndTime'].value = end_time

            # --- Update the frame uniform ---
            if 'iFrame' in prog: prog['iFrame'].value = iFrame

            # --- Pass amplitude data into the shader uniforms ---
            if 'u_amp_top' in prog: prog['u_amp_top'].value = audio_amp_top
            if 'u_amp_bottom' in prog: prog['u_amp_bottom'].value = audio_amp_bottom

            # --- Map the audio sync values ---
            if 'iMusicSync0' in prog: prog['iMusicSync0'].value = audio_sync_data.get('sync_value_1', 0.0)
            if 'iMusicSync1' in prog: prog['iMusicSync1'].value = audio_sync_data.get('sync_value_2', 0.0)
            if 'iMusicSync2' in prog: prog['iMusicSync2'].value = audio_sync_data.get('sync_value_3', 0.0)

        try:
            # -------------------------------------------------------------
            # PASS 1: RENDER TO BUFFER A (If it exists)
            # -------------------------------------------------------------
            if prog_A and ping_pong:
                # Target the write buffer
                ping_pong.fbo_write.use()
                
                apply_uniforms(prog_A)

                # Bind inputs for Buffer A
                # Convention: iChannel0 usually reads from Buffer A's previous frame
                ping_pong.tex_read.use(location=0)
                
                # Bind standard textures to remaining slots
                for i in range(1, 4):
                    if textures[i]:
                        textures[i].update(current_time)
                        textures[i].use(location=i)
                
                # Draw Pass 1
                vao_A.render(moderngl.TRIANGLE_STRIP)

            # -------------------------------------------------------------
            # PASS 2: RENDER MAIN IMAGE (To Screen / Base Framebuffer)
            # -------------------------------------------------------------
            # Return target to the default screen buffer (0 in standard OpenGL, or whatever Pygame/ModernGL uses)
            self.ctx.screen.use()

            apply_uniforms(main_prog)

            # Bind inputs for Main Image
            if ping_pong:
                # If we have a Buffer A, Main Image's iChannel0 reads the result we just wrote!
                ping_pong.tex_write.use(location=0)
            else:
                # otherwise, fall back to the effect's defined material_1 (textures[0]).
                tex0 = textures[0]
                if tex0 is not None:
                    tex0.update(current_time)
                    tex0.use(location=0)

            # For iChannel1, iChannel2, iChannel3:
            for i in range(1, 4):
                tex = textures[i]
                if tex is not None:
                    tex.update(current_time)
                    tex.use(location=i)

            # Draw Pass 2
            main_vao.render(moderngl.TRIANGLE_STRIP)

            # -------------------------------------------------------------
            # PASS 3: PING-PONG SWAP
            # -------------------------------------------------------------
            if ping_pong:
                ping_pong.swap()

        except moderngl.Error as e:
            print(f"ModernGL error in effect '{effect_data.get('name')}': {e}")
        except Exception as e:
            print(f"Unexpected error rendering effect '{effect_data.get('name')}': {e}")

