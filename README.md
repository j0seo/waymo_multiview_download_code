# Waymo Multi-View Video Extraction Pipeline

- This code is brought and modified from https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/scripts/download_waymo.sh 

- This code is generated with the help of Claude Code.

Efficient batch processing pipeline for downloading Waymo Open Dataset tfrecords and extracting multi-view videos while minimizing disk usage.

## Overview

This pipeline processes the Waymo Open Dataset in batches:
1. Download raw tfrecord files (100 files at a time)
2. Extract synchronized multi-view videos (5 cameras per segment)
3. Delete raw tfrecords to save disk space (~92% storage savings)
4. Repeat for the next batch

## Directory Structure

```
waymo_processing/
├── raw/          # Temporary download directory (auto-deleted after processing)
└── extracted/    # Final extracted videos
    └── input/
        ├── <segment_id>/
        │   ├── pinhole_front.mp4
        │   ├── pinhole_front_left.mp4
        │   ├── pinhole_front_right.mp4
        │   ├── pinhole_side_left.mp4
        │   └── pinhole_side_right.mp4
        └── ...
```

## Files

- `convert_waymo.py` - Extracts videos from tfrecord files
- `download_waymo_batch.sh` - Downloads specific index range of files
- `process_waymo_batches.sh` - Main batch processing pipeline
- `pyproject.toml` / `uv.lock` - Python dependencies (managed by `uv`)

## Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) package manager
- Google Cloud SDK (`gsutil`) configured with Waymo dataset access
- Sufficient disk space (~100GB for temporary storage during processing)

## Installation

```bash
# Clone the repository
git clone https://github.com/j0seo/waymo_multiview_download_code.git
cd waymo_multiview_download_code

# Install dependencies with uv
uv sync
```

## Usage

### 1. Full Automated Batch Processing (Recommended)

Process all 798 files in batches of 100:

```bash
cd waymo_processing
./process_waymo_batches.sh
```

The script will automatically:
1. Download 100 tfrecord files
2. Extract videos from each file
3. Delete raw tfrecords
4. Proceed to next batch

### 2. Download Specific Batch

Download only a specific index range:

```bash
# Download files 1-100
./download_waymo_batch.sh 1 100 waymo_training_all.lst /path/to/output/raw training

# Download files 101-200
./download_waymo_batch.sh 101 200 waymo_training_all.lst /path/to/output/raw training
```

### 3. Manual Extraction

Extract videos from already downloaded tfrecords:

```bash
uv run convert_waymo.py --num_workers 1 --input_dir /path/to/raw
```

## Configuration

Edit `process_waymo_batches.sh` to customize:

```bash
BATCH_SIZE=100          # Files per batch (default: 100)
NUM_WORKERS=1           # Conversion workers (default: 1 for TensorFlow stability)
SOURCE_TYPE="training"  # 'training' or 'validation'
```

## Output Format

Each segment produces 5 synchronized videos:
- `pinhole_front.mp4` - Front camera
- `pinhole_front_left.mp4` - Front-left camera
- `pinhole_front_right.mp4` - Front-right camera
- `pinhole_side_left.mp4` - Side-left camera
- `pinhole_side_right.mp4` - Side-right camera

**Video specifications:**
- Frame rate: 10 Hz (native Waymo recording rate)
- Codec: H.264 (libx264)
- Pixel format: yuv420p
- Duration: ~20 seconds per segment (~200 frames)

## Monitoring Progress

```bash
# Check log file
tail -f batch_processing.log

# Count extracted sequences
ls extracted/input/ | wc -l

# Check disk usage
du -sh extracted/
```

## Running in tmux (Recommended)

For long-running processes:

```bash
# Start new tmux session
tmux new -s waymo

# Run the pipeline
cd waymo_processing
./process_waymo_batches.sh

# Detach: Ctrl+B, then D
# Reattach: tmux attach -t waymo
```

## Storage Efficiency

- Raw tfrecord: ~100GB per 100 files
- Extracted videos: ~8GB per 100 files
- **Storage savings: ~92%**

## Dataset Statistics

- Total files: 798 segments
- Total batches: 8 batches
- Final output size: ~64GB (compressed videos)
- Estimated processing time: 4-5 hours (varies by network/hardware)

## Data Format

Each segment contains:
- **One continuous driving sequence** (~20 seconds)
- **5 synchronized camera views**
- **No LiDAR or label data** (only camera images extracted)

Verified properties:
- All frames in a segment share the same context ID
- Uniform 10Hz frame rate (100ms intervals)
- No temporal gaps within segments

## License

This code is adapted from NVIDIA's Cosmos project scripts. See individual files for license information.

## Acknowledgments

- Original conversion script from [NVIDIA Cosmos](https://github.com/NVIDIA/Cosmos)
- [Waymo Open Dataset](https://waymo.com/open/)
