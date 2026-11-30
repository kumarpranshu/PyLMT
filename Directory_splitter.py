#!/usr/bin/python3

import os

def create_shortcuts(source_dir, even_dir, odd_dir):
    # Iterate through files in the source directory
    for filename in os.listdir(source_dir):
        # Check if the file is a regular file
        if os.path.isfile(os.path.join(source_dir, filename)):
            # Extract the file number
            try:
                file_number = int(filename.split('.')[0][-1])
            except Exception as e:
                continue
            # Check if the file number is even or odd
            if file_number % 2 == 0:
                # Create a shortcut for even-numbered files
                try:
                    os.symlink(os.path.join(source_dir, filename), os.path.join(even_dir, filename))
                except Exception as e:
                    continue
            else:
                # Create a shortcut for odd-numbered files
                try:
                    os.symlink(os.path.join(source_dir, filename), os.path.join(odd_dir, filename))
                except Exception as e:
                    continue

# Example usage
source_directory = '/home/ilmt/transient_detection/Science_images'
even_numbered_directory = '/home/ilmt/transient_detection/Even_images'
odd_numbered_directory = '/home/ilmt/transient_detection/Odd_images'

create_shortcuts(source_directory, even_numbered_directory, odd_numbered_directory)