"""
Audio Extraction Script for Hindi Lip-Sync Project
===================================================
Extracts mono 16kHz WAV audio from video files using FFmpeg.

Usage:
    python scripts/extract_audio.py --video_dir data/hindi/videos --audio_dir data/hindi/audios

CPU-only, Windows compatible.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
from typing import Tuple
from datetime import datetime


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available."""
    try:
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def extract_audio(video_path: str, audio_path: str, sample_rate: int = 16000) -> Tuple[bool, str]:
    """
    Extract audio from video file.
    
    Args:
        video_path: Path to input video file
        audio_path: Path for output WAV file
        sample_rate: Target sample rate (default 16000)
    
    Returns:
        Tuple of (success, message)
    """
    try:
        # FFmpeg command for mono 16kHz WAV extraction
        cmd = [
            'ffmpeg',
            '-y',                    # Overwrite output
            '-i', video_path,        # Input file
            '-vn',                   # No video
            '-acodec', 'pcm_s16le',  # PCM 16-bit little-endian
            '-ar', str(sample_rate), # Sample rate
            '-ac', '1',              # Mono
            '-loglevel', 'error',    # Only show errors
            audio_path
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
        )
        
        if result.returncode != 0:
            return False, f"FFmpeg error: {result.stderr.strip()}"
        
        # Verify output file exists and has content
        if os.path.exists(audio_path) and os.path.getsize(audio_path) > 0:
            return True, "Success"
        else:
            return False, "Output file is empty or missing"
            
    except subprocess.TimeoutExpired:
        return False, "Timeout: extraction took too long"
    except Exception as e:
        return False, f"Error: {str(e)}"


def process_videos(video_dir: str, audio_dir: str, skip_existing: bool = True) -> None:
    """
    Process all videos in directory and extract audio.
    
    Args:
        video_dir: Directory containing video files
        audio_dir: Directory for output audio files
        skip_existing: Skip files that already have extracted audio
    """
    # Create output directory
    os.makedirs(audio_dir, exist_ok=True)
    
    # Find all video files
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv']
    video_files = []
    
    video_path = Path(video_dir)
    for ext in video_extensions:
        video_files.extend(video_path.glob(f'*{ext}'))
        video_files.extend(video_path.glob(f'*{ext.upper()}'))
    
    video_files = sorted(set(video_files))
    
    if not video_files:
        print(f"❌ No video files found in: {video_dir}")
        return
    
    print(f"📁 Found {len(video_files)} video files")
    print(f"📂 Output directory: {audio_dir}")
    print("-" * 50)
    
    # Counters
    success_count = 0
    skip_count = 0
    fail_count = 0
    failed_files = []
    
    for i, video_file in enumerate(video_files, 1):
        video_name = video_file.stem
        audio_path = os.path.join(audio_dir, f"{video_name}.wav")
        
        # Check if already exists
        if skip_existing and os.path.exists(audio_path):
            skip_count += 1
            print(f"  [{i}/{len(video_files)}] ⏭️  Skipped (exists): {video_name}")
            continue
        
        # Extract audio
        success, message = extract_audio(str(video_file), audio_path)
        
        if success:
            success_count += 1
            print(f"  [{i}/{len(video_files)}] ✅ Extracted: {video_name}")
        else:
            fail_count += 1
            failed_files.append((video_name, message))
            print(f"  [{i}/{len(video_files)}] ❌ Failed: {video_name} - {message}")
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 EXTRACTION SUMMARY")
    print("=" * 50)
    print(f"✅ Successfully extracted: {success_count}")
    print(f"⏭️  Skipped (already exist): {skip_count}")
    print(f"❌ Failed: {fail_count}")
    print(f"📁 Total processed: {len(video_files)}")
    
    if failed_files:
        print(f"\n⚠️  Failed files:")
        for name, reason in failed_files[:10]:
            print(f"   - {name}: {reason}")
        if len(failed_files) > 10:
            print(f"   ... and {len(failed_files) - 10} more")


def main():
    parser = argparse.ArgumentParser(
        description='Extract audio from videos for Hindi lip-sync dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/extract_audio.py --video_dir data/hindi/videos --audio_dir data/hindi/audios
  python scripts/extract_audio.py --video_dir data/hindi/videos --audio_dir data/hindi/audios --no_skip
        """
    )
    parser.add_argument(
        '--video_dir',
        type=str,
        default='data/hindi/videos',
        help='Directory containing video files (default: data/hindi/videos)'
    )
    parser.add_argument(
        '--audio_dir',
        type=str,
        default='data/hindi/audios',
        help='Directory for output audio files (default: data/hindi/audios)'
    )
    parser.add_argument(
        '--sample_rate',
        type=int,
        default=16000,
        help='Target audio sample rate (default: 16000)'
    )
    parser.add_argument(
        '--no_skip',
        action='store_true',
        help='Do not skip existing files, overwrite them'
    )
    
    args = parser.parse_args()
    
    print("\n🎬 Hindi Lip-Sync Audio Extractor")
    print("=" * 50)
    
    # Check for ffmpeg
    if not check_ffmpeg():
        print("❌ Error: ffmpeg not found!")
        print("   Please install FFmpeg and ensure it's in your PATH.")
        print("   Download from: https://ffmpeg.org/download.html")
        sys.exit(1)
    
    print("✅ ffmpeg found")
    
    # Check video directory exists
    if not os.path.exists(args.video_dir):
        print(f"❌ Error: Video directory not found: {args.video_dir}")
        sys.exit(1)
    
    # Process videos
    process_videos(
        video_dir=args.video_dir,
        audio_dir=args.audio_dir,
        skip_existing=not args.no_skip
    )
    
    print("\n✅ Audio extraction complete!")


if __name__ == '__main__':
    main()
