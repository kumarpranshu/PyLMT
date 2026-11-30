#!/bin/bash

# Set default values
reference_dir="/home/ilmt/transient_detection/Reference_images/"
science_dir=$(pwd)
outpath="/home/ilmt/transient_detection/PyLMT_outputs/"
archive_path="/home/ilmt/transient_detection/PyLMT_outputs/"
filtered_archive_path="/home/ilmt/transient_detection/PyLMT_outputs/"
hr_limit=8760
extend_size=0
detection_threshold=4

# Define a usage function
usage() {
    echo "Usage: $0 [reference_dir] [science_dir] [outpath] [archive_path] [filtered_archive_path] [hr_limit] [extend_size] [detection_threshold]"
    echo "Default values will be used if not provided."
}

# Check for command-line arguments
if [ $# -gt 0 ]; then
    if [ $# -eq 8 ]; then
        reference_dir=$1
        science_dir=$2
        outpath=$3
        archive_path=$4
        filtered_archive_path=$5
        hr_limit=$6
	extend_size=$7
	detection_threshold=$8
    elif [ $# -eq 4 ]; then
	reference_dir=$1
	extend_size=$2
	detection_threshold=$3
	hr_limit=$4
    elif [ $# -eq 3 ]; then
	reference_dir=$1
	extend_size=$2
	detection_threshold=$3
    elif [ $# -eq 2 ]; then
        reference_dir=$1
	extend_size=$2
    elif [ $# -eq 1 ]; then
        reference_dir=$1
    else
        usage
        exit 1
    fi
fi

# Validate directories
for dir in "$reference_dir" "$science_dir" "$outpath" "$archive_path" "$filtered_archive_path"; do
    if [ ! -d "$dir" ]; then
        echo "Error: Directory '$dir' does not exist."
        exit 1
    fi
done

while true; do
    # Run the Python script
    python3 /home/ilmt/transient_detection/PyLMT/Bash_PyLMT.py "$reference_dir" "$science_dir" "$outpath" "$archive_path" "$filtered_archive_path" "$hr_limit" "$extend_size" "$detection_threshold"
    rsync --remove-source-files -a --update /home/ilmt/transient_detection/difference_images/*.fits qqqq@000.00.0.000:/home/ilmt_nas/difference_images/

    # Check the exit status of the Python script
    if [ $? -ne 0 ]; then
        # If the Python script exited with an error, wait and restart
        echo "Python script exited with an error. Waiting for 10 seconds before restarting..."
        sleep 10
    else
        # If the Python script executed successfully, exit the loop
        break
    fi
done
