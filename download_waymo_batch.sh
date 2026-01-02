#!/bin/bash
# Download Waymo data by index range
# Usage: ./download_waymo_batch.sh <start_index> <end_index> <list_file> <dest_dir> [source_type]
# Example: ./download_waymo_batch.sh 1 100 waymo_training_all.lst /data/waymo training

start_idx=$1
end_idx=$2
lst=$3
dest=$4
source_type=${5:-training}

if [ -z "$start_idx" ] || [ -z "$end_idx" ] || [ -z "$lst" ] || [ -z "$dest" ]; then
    echo "Usage: $0 <start_index> <end_index> <list_file> <dest_dir> [source_type]"
    echo "Example: $0 1 100 waymo_training_all.lst /data/waymo training"
    exit 1
fi

if [ ! -f "$lst" ]; then
    echo "Error: List file '$lst' not found"
    exit 1
fi

# Validate indices
total_files=$(wc -l < "$lst")
if [ "$start_idx" -lt 1 ] || [ "$start_idx" -gt "$total_files" ]; then
    echo "Error: start_index must be between 1 and $total_files"
    exit 1
fi

if [ "$end_idx" -lt "$start_idx" ] || [ "$end_idx" -gt "$total_files" ]; then
    echo "Error: end_index must be between $start_idx and $total_files"
    exit 1
fi

# Set source bucket based on type
if [ "$source_type" = "training" ]; then
    source=gs://waymo_open_dataset_v_1_4_2/individual_files/training
elif [ "$source_type" = "validation" ]; then
    source=gs://waymo_open_dataset_v_1_4_2/individual_files/validation
else
    echo "Error: source_type must be 'training' or 'validation'"
    exit 1
fi

mkdir -p "$dest"

batch_size=$((end_idx - start_idx + 1))

echo "=========================================="
echo "Waymo Dataset Batch Download"
echo "=========================================="
echo "Source: $source"
echo "Destination: $dest"
echo "Index range: $start_idx to $end_idx ($batch_size files)"
echo "Total files in list: $total_files"
echo "=========================================="

success_count=0
fail_count=0

# Extract the specified range from the list file
sed -n "${start_idx},${end_idx}p" "$lst" | while IFS= read -r filename; do
    # Skip empty lines
    [ -z "$filename" ] && continue

    current_line=$((start_idx + success_count + fail_count))

    # Add .tfrecord extension if not present
    if [[ "$filename" != *.tfrecord ]]; then
        filename="${filename}.tfrecord"
    fi

    # Check if already exists
    if [ -f "${dest}/${filename}" ]; then
        echo "[${current_line}/${total_files}] ✓ Skipping $filename (already exists)"
        success_count=$((success_count + 1))
        continue
    fi

    echo "[${current_line}/${total_files}] Downloading $filename ..."
    gsutil -m cp -n "${source}/${filename}" "${dest}/"

    if [ $? -eq 0 ]; then
        echo "[${current_line}/${total_files}] ✓ Successfully downloaded $filename"
        success_count=$((success_count + 1))
    else
        echo "[${current_line}/${total_files}] ✗ Failed to download $filename"
        fail_count=$((fail_count + 1))
    fi
done

echo "=========================================="
echo "Batch Download Complete!"
echo "Successfully downloaded/verified: ${success_count}/${batch_size} files"
echo "Failed: ${fail_count}/${batch_size} files"
echo "=========================================="
