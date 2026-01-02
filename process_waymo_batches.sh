#!/bin/bash
# Process Waymo data in batches: download -> extract -> delete raw data
# Usage: ./process_waymo_batches.sh

set -e  # Exit on error

# Configuration
LIST_FILE="/root/cosmos-predict2.5/waymo_training_all.lst"
BASE_DIR="/mnt/image-net-full/junyoung/datasets/waymo/full_loop"
RAW_DIR="${BASE_DIR}/raw"
OUTPUT_DIR="${BASE_DIR}/extracted"
BATCH_SIZE=100  # Files per batch
SOURCE_TYPE="training"
NUM_WORKERS=1  # Sequential processing (more stable with TensorFlow)

# Get total number of files
TOTAL_FILES=$(wc -l < "$LIST_FILE")
TOTAL_BATCHES=$(( (TOTAL_FILES + BATCH_SIZE - 1) / BATCH_SIZE ))

echo "=========================================="
echo "Waymo Batch Processing Pipeline"
echo "=========================================="
echo "Total files: $TOTAL_FILES"
echo "Batch size: $BATCH_SIZE"
echo "Total batches: $TOTAL_BATCHES"
echo "Raw data directory: $RAW_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "=========================================="
echo ""

# Create directories
mkdir -p "$RAW_DIR"
mkdir -p "$OUTPUT_DIR/input"

# Log file
LOG_FILE="/root/waymo_processing/batch_processing.log"
echo "$(date): Starting batch processing" > "$LOG_FILE"

# Process each batch
for ((batch=1; batch<=TOTAL_BATCHES; batch++)); do
    start_idx=$(( (batch - 1) * BATCH_SIZE + 1 ))
    end_idx=$(( batch * BATCH_SIZE ))

    # Adjust end_idx for last batch
    if [ $end_idx -gt $TOTAL_FILES ]; then
        end_idx=$TOTAL_FILES
    fi

    batch_files=$(( end_idx - start_idx + 1 ))

    echo ""
    echo "=========================================="
    echo "Processing Batch $batch/$TOTAL_BATCHES"
    echo "Index range: $start_idx to $end_idx ($batch_files files)"
    echo "=========================================="
    echo ""

    # Step 1: Download batch
    echo "[Step 1/3] Downloading batch $batch..."
    bash /root/waymo_processing/download_waymo_batch.sh \
        "$start_idx" "$end_idx" "$LIST_FILE" "$RAW_DIR" "$SOURCE_TYPE"

    if [ $? -ne 0 ]; then
        echo "ERROR: Download failed for batch $batch" | tee -a "$LOG_FILE"
        echo "Skipping to next batch..."
        continue
    fi

    # Check how many tfrecord files are in the directory
    tfrecord_count=$(find "$RAW_DIR" -maxdepth 1 -name "*.tfrecord" | wc -l)
    echo "Found $tfrecord_count tfrecord files to process"

    if [ $tfrecord_count -eq 0 ]; then
        echo "WARNING: No tfrecord files found. Skipping extraction." | tee -a "$LOG_FILE"
        continue
    fi

    # Step 2: Extract videos
    echo ""
    echo "[Step 2/3] Extracting videos from batch $batch..."
    cd /root/waymo_processing
    uv run convert_waymo.py --num_workers "$NUM_WORKERS" --input_dir "$RAW_DIR"

    if [ $? -ne 0 ]; then
        echo "ERROR: Extraction failed for batch $batch" | tee -a "$LOG_FILE"
        echo "Raw files preserved in $RAW_DIR for manual inspection"
        read -p "Continue to next batch? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
        continue
    fi

    # Step 3: Delete raw tfrecord files to save space
    echo ""
    echo "[Step 3/3] Cleaning up raw data for batch $batch..."
    deleted_count=0
    for tfrecord in "$RAW_DIR"/*.tfrecord; do
        if [ -f "$tfrecord" ]; then
            rm -f "$tfrecord"
            deleted_count=$((deleted_count + 1))
        fi
    done
    echo "Deleted $deleted_count raw tfrecord files"

    # Log progress
    echo "$(date): Completed batch $batch/$TOTAL_BATCHES (indices $start_idx-$end_idx)" >> "$LOG_FILE"

    # Show disk usage
    echo ""
    echo "Current disk usage:"
    du -sh "$OUTPUT_DIR"

    echo ""
    echo "✓ Batch $batch/$TOTAL_BATCHES complete!"
    echo "=========================================="

    # Small delay between batches
    sleep 2
done

echo ""
echo "=========================================="
echo "All Batches Complete!"
echo "=========================================="
echo "Total batches processed: $TOTAL_BATCHES"
echo "Output directory: $OUTPUT_DIR"
echo "Final disk usage:"
du -sh "$OUTPUT_DIR"
echo ""
echo "Log file: $LOG_FILE"
echo "=========================================="
