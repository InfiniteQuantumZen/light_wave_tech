# console_manager.py

import random
import pygame
import sys

#______________________________________________________________________________________________________
#___CONSOLE_THING_A_MAJIG______________

WHITE       = (255, 255, 255)
BASS_COLOR  = (250, 34, 197) # Magenta
SNARE_COLOR = (50, 255, 50)  # Green
HIHAT_COLOR = (8, 224, 240)  # Cyan
audio_bar_vis_colors = [BASS_COLOR, SNARE_COLOR, HIHAT_COLOR]

# --- Console audio bar ---
def audio_bar_visualizer(surface, x, y, values):
    BASS_COLOR  = (250, 34, 197) # MAGENTA # (255, 50, 50)   # Red
    SNARE_COLOR = (50, 255, 50)  # GREEN
    HIHAT_COLOR = (8, 224, 240)  # CYAN    # (50, 150, 255) # Blue
    colors = [BASS_COLOR, SNARE_COLOR, HIHAT_COLOR]

    # Bar properties
    bar_width = 20
    max_bar_height = 80
    gap = 10
    #start_x = (SCREEN_WIDTH - (3 * bar_width + 2 * gap)) // 2
    #ground_y = SCREEN_HEIGHT - 30

    start_x = (x - (3 * bar_width + 2 * gap))
    ground_y = y - 30

    """font = pygame.font.SysFont(None, 24)
    labels = [
        font.render("BASS", True, (255, 255, 255)),
        font.render("SNARE", True, (255, 255, 255)),
        font.render("HI-HAT", True, (255, 255, 255))
    ]"""

    # Draw the bars
    for i in range(3):
        # Calculate height in pixels
        current_height = int(1 + values[i] * max_bar_height)
            
        x_pos = start_x + i * (bar_width + gap)
        # Y position is ground minus height (to grow upwards)
        y_pos = ground_y - current_height
            
        # Draw rectangle: (x, y, width, height)
        pygame.draw.rect(surface, colors[i], (x_pos, y_pos, bar_width, current_height))
            
        # Draw labels
        #label_x = x_pos + (bar_width - labels[i].get_width()) // 2
        #screen.blit(labels[i], (label_x, ground_y + 5))

# --- The Output Interceptor ---
class PygameConsole:
    def __init__(self):
        self.lines = []
        self.current_line = ""

    def write(self, text):
        # Print to the real background console just in case
        sys.__stdout__.write(text)
        
        # Process the incoming text
        for char in text:
            if char == '\n':
                # Save the FULL line (no truncation here anymore!)
                self.lines.append(self.current_line)
                self.current_line = ""
            else:
                self.current_line += char

    def get_buffer_contents(self):
        return self.lines

    def flush(self):
        pass

# --- The Reusable Renderer ---
def draw_console(console_obj, target_surface, font, start_x, start_y, max_height, max_chars, color=WHITE):
    line_height = font.get_linesize()
    
    # Calculate how many lines fit in this specific box
    max_lines = max_height // line_height

    # Combine finished lines with whatever is currently being typed
    display_lines = console_obj.lines + [console_obj.current_line]

    # SCROLLING MAGIC: Only take the last X lines that fit
    visible_lines = display_lines[-max_lines:]

    # Draw each visible line
    for index, text in enumerate(visible_lines):
        # Truncate text specifically for THIS screen copy
        if len(text) > max_chars:
            text = f"{text[:max_chars]}..."
            
        # Render the text into an image (Surface)
        text_surface = font.render(text, True, color)
    
        # Calculate Y position (start_y is the top of your console box)
        y_pos = start_y + (index * line_height)
    
        # Paste (blit) the text onto the requested surface
        target_surface.blit(text_surface, (start_x, y_pos))

class FileStreamConsole:
    def __init__(self, filepath, max_history=200):
        self.lines = []
        self.current_line = ""
        self.max_history = max_history
        
        # 1. Load the entire text file into memory
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                self.content = f.read()
        except FileNotFoundError:
            self.content = "ERROR: File not found.\n"
            
        if not self.content:
            self.content = " " # Fallback for empty files

        # 2. Pick a random starting index
        self.position = random.randint(0, len(self.content) - 1)

    def update(self, chars_per_tick=1):
        """Call this in your main loop to pull the next chunk of text."""
        chunk = ""
        # Pull the next N characters
        for _ in range(chars_per_tick):
            chunk += self.content[self.position]
            # Move position forward, loop back to 0 if at the end of the file
            self.position = (self.position + 1) % len(self.content)
            
        # 3. Process the pulled characters into lines
        for char in chunk:
            if char == '\n':
                self.lines.append(self.current_line)
                self.current_line = ""
                
                # Prevent memory leaks: discard old lines we can't see anyway
                if len(self.lines) > self.max_history:
                    self.lines.pop(0) 
            else:
                self.current_line += char
