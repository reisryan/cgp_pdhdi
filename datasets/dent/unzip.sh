#!/bin/bash

# Loop through all .zip files in the current directory
for zipfile in *.zip; do
    # Check if the file actually exists to handle cases with no zip files
    [ -e "$zipfile" ] || continue

    # Get the filename without the .zip extension
    # ${var%pattern} removes the shortest match of pattern from the end
    target_dir="${zipfile%.zip}"

    # Create the directory (use -p to avoid errors if it already exists)
    mkdir -p "$target_dir"

    # Unzip the file into the new directory
    # -q: quiet mode (suppress output)
    # -d: specify destination directory
    echo "Extracting '$zipfile' into '$target_dir'..."
    unzip -q "$zipfile" -d "$target_dir"
done

echo "All done!"
