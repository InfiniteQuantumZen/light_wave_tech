from pathlib import Path

# 1. Set the path to your shaders folder
folder = Path("sha")
suffix_to_strip = "_bufA"

# 2. Scan the folder
for file_path in folder.iterdir():
    # Check if it's a file and its name (without extension) ends with _bufA
    if file_path.is_file() and file_path.stem.endswith(suffix_to_strip):
        
        # Strip the suffix from the stem and keep the original extension
        new_stem = file_path.stem.removesuffix(suffix_to_strip)
        new_path = file_path.with_stem(new_stem)
        
        # Safety check: prevent accidentally overwriting an existing file
        if new_path.exists():
            print(f"Skipping '{file_path.name}': '{new_path.name}' already exists.")
        else:
            print(f"Renaming: '{file_path.name}' -> '{new_path.name}'")
            file_path.rename(new_path)
