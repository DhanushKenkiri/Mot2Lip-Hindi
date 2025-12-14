"""
Dataset Validation Script for Hindi Lip-Sync Project
=====================================================
Validates the Hindi dataset structure and file integrity.

Checks:
- Each video has a corresponding audio file
- Audio files are 16kHz mono WAV
- Video files are 25 FPS
- Reports missing or invalid samples

Usage:
    python scripts/validate_dataset.py --data_root data/hindi

CPU-only, Windows compatible.
"""

import os
import sys
import argparse
import subprocess
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ValidationResult:
    """Stores validation results for a single sample."""
    video_path: str
    audio_path: Optional[str] = None
    video_exists: bool = False
    audio_exists: bool = False
    video_fps: Optional[float] = None
    audio_sample_rate: Optional[int] = None
    audio_channels: Optional[int] = None
    errors: List[str] = field(default_factory=list)
    
    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


@dataclass
class ValidationSummary:
    """Stores overall validation summary."""
    total_videos: int = 0
    total_audios: int = 0
    valid_pairs: int = 0
    missing_audio: int = 0
    missing_video: int = 0
    invalid_fps: int = 0
    invalid_audio_format: int = 0
    errors: List[str] = field(default_factory=list)
    results: List[ValidationResult] = field(default_factory=list)


def get_media_info(file_path: str) -> Optional[Dict]:
    """
    Get media file information using ffprobe.
    Returns None if ffprobe fails or file doesn't exist.
    """
    if not os.path.exists(file_path):
        return None
    
    try:
        cmd = [
            'ffprobe',
            '-v', 'quiet',
            '-print_format', 'json',
            '-show_streams',
            '-show_format',
            file_path
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
        )
        
        if result.returncode != 0:
            return None
            
        return json.loads(result.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError, FileNotFoundError) as e:
        return None


def get_video_fps(media_info: Dict) -> Optional[float]:
    """Extract FPS from ffprobe media info."""
    if not media_info or 'streams' not in media_info:
        return None
    
    for stream in media_info['streams']:
        if stream.get('codec_type') == 'video':
            # Try r_frame_rate first (more reliable)
            fps_str = stream.get('r_frame_rate', stream.get('avg_frame_rate', ''))
            if '/' in fps_str:
                try:
                    num, den = map(int, fps_str.split('/'))
                    if den != 0:
                        return round(num / den, 2)
                except ValueError:
                    pass
    return None


def get_audio_info(media_info: Dict) -> Tuple[Optional[int], Optional[int]]:
    """Extract sample rate and channels from ffprobe media info."""
    if not media_info or 'streams' not in media_info:
        return None, None
    
    for stream in media_info['streams']:
        if stream.get('codec_type') == 'audio':
            sample_rate = stream.get('sample_rate')
            channels = stream.get('channels')
            return (
                int(sample_rate) if sample_rate else None,
                int(channels) if channels else None
            )
    return None, None


def find_corresponding_audio(video_path: str, audio_dir: str) -> Optional[str]:
    """
    Find the corresponding audio file for a video.
    Looks for audio with the same base name in the audio directory.
    """
    video_name = Path(video_path).stem
    audio_extensions = ['.wav', '.WAV']
    
    for ext in audio_extensions:
        audio_path = os.path.join(audio_dir, video_name + ext)
        if os.path.exists(audio_path):
            return audio_path
    
    return None


def validate_sample(video_path: str, audio_dir: str) -> ValidationResult:
    """Validate a single video-audio pair."""
    result = ValidationResult(video_path=video_path)
    
    # Check video exists
    if os.path.exists(video_path):
        result.video_exists = True
    else:
        result.errors.append("Video file not found")
        return result
    
    # Find corresponding audio
    audio_path = find_corresponding_audio(video_path, audio_dir)
    result.audio_path = audio_path
    
    if audio_path and os.path.exists(audio_path):
        result.audio_exists = True
    else:
        result.errors.append("Corresponding audio file not found")
    
    # Validate video FPS
    video_info = get_media_info(video_path)
    if video_info:
        fps = get_video_fps(video_info)
        result.video_fps = fps
        if fps is not None:
            # Allow small tolerance for FPS (24.9 - 25.1)
            if not (24.5 <= fps <= 25.5):
                result.errors.append(f"Video FPS is {fps}, expected ~25")
        else:
            result.errors.append("Could not determine video FPS")
    else:
        result.errors.append("Could not read video metadata")
    
    # Validate audio format
    if result.audio_exists and result.audio_path:
        audio_info = get_media_info(result.audio_path)
        if audio_info:
            sample_rate, channels = get_audio_info(audio_info)
            result.audio_sample_rate = sample_rate
            result.audio_channels = channels
            
            if sample_rate is not None and sample_rate != 16000:
                result.errors.append(f"Audio sample rate is {sample_rate}Hz, expected 16000Hz")
            
            if channels is not None and channels != 1:
                result.errors.append(f"Audio has {channels} channels, expected mono (1)")
            
            # Check if it's actually a WAV file
            if result.audio_path and not result.audio_path.lower().endswith('.wav'):
                result.errors.append("Audio file is not a WAV file")
        else:
            result.errors.append("Could not read audio metadata")
    
    return result


def validate_dataset(data_root: str, video_dir: str = "videos", audio_dir: str = "audios") -> ValidationSummary:
    """
    Validate the entire dataset.
    
    Args:
        data_root: Root directory of the dataset (e.g., data/hindi)
        video_dir: Subdirectory containing videos
        audio_dir: Subdirectory containing audios
    
    Returns:
        ValidationSummary with all results
    """
    summary = ValidationSummary()
    
    video_path = os.path.join(data_root, video_dir)
    audio_path = os.path.join(data_root, audio_dir)
    
    # Check directories exist
    if not os.path.exists(video_path):
        summary.errors.append(f"Video directory not found: {video_path}")
        print(f"❌ Video directory not found: {video_path}")
        return summary
    
    if not os.path.exists(audio_path):
        summary.errors.append(f"Audio directory not found: {audio_path}")
        print(f"⚠️  Audio directory not found: {audio_path}")
        # Continue anyway to report missing audio files
    
    # Find all video files
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(Path(video_path).glob(f'*{ext}'))
        video_files.extend(Path(video_path).glob(f'**/*{ext}'))  # Include subdirectories
    
    video_files = list(set(video_files))  # Remove duplicates
    summary.total_videos = len(video_files)
    
    if summary.total_videos == 0:
        summary.errors.append("No video files found in dataset")
        print(f"❌ No video files found in: {video_path}")
        return summary
    
    print(f"📁 Found {summary.total_videos} video files")
    print(f"🔍 Validating dataset...")
    print("-" * 50)
    
    # Validate each video
    for i, video_file in enumerate(video_files, 1):
        video_file_str = str(video_file)
        result = validate_sample(video_file_str, audio_path)
        summary.results.append(result)
        
        if result.is_valid:
            summary.valid_pairs += 1
        else:
            # Categorize errors
            for error in result.errors:
                if "audio file not found" in error.lower():
                    summary.missing_audio += 1
                elif "fps" in error.lower():
                    summary.invalid_fps += 1
                elif "sample rate" in error.lower() or "channels" in error.lower():
                    summary.invalid_audio_format += 1
        
        # Progress indicator
        if i % 10 == 0 or i == summary.total_videos:
            print(f"  Processed {i}/{summary.total_videos} files...", end='\r')
    
    print()  # New line after progress
    
    # Count audio files
    if os.path.exists(audio_path):
        audio_files = list(Path(audio_path).glob('*.wav')) + list(Path(audio_path).glob('*.WAV'))
        summary.total_audios = len(audio_files)
    
    return summary


def print_summary(summary: ValidationSummary) -> None:
    """Print a formatted validation summary."""
    print("\n" + "=" * 50)
    print("📊 DATASET VALIDATION SUMMARY")
    print("=" * 50)
    
    print(f"\n📹 Total videos found:     {summary.total_videos}")
    print(f"🔊 Total audios found:     {summary.total_audios}")
    print(f"✅ Valid video-audio pairs: {summary.valid_pairs}")
    
    print(f"\n⚠️  Issues found:")
    print(f"   Missing audio files:    {summary.missing_audio}")
    print(f"   Invalid video FPS:      {summary.invalid_fps}")
    print(f"   Invalid audio format:   {summary.invalid_audio_format}")
    
    if summary.valid_pairs == summary.total_videos:
        print(f"\n🎉 All samples are valid!")
    else:
        invalid_count = summary.total_videos - summary.valid_pairs
        print(f"\n⚠️  {invalid_count} samples have issues")
    
    # Print detailed errors for invalid samples
    invalid_samples = [r for r in summary.results if not r.is_valid]
    if invalid_samples and len(invalid_samples) <= 20:
        print(f"\n📋 Detailed issues ({len(invalid_samples)} samples):")
        print("-" * 50)
        for result in invalid_samples[:20]:
            video_name = Path(result.video_path).name
            print(f"\n  {video_name}:")
            for error in result.errors:
                print(f"    ❌ {error}")
    elif invalid_samples:
        print(f"\n📋 First 20 of {len(invalid_samples)} invalid samples:")
        print("-" * 50)
        for result in invalid_samples[:20]:
            video_name = Path(result.video_path).name
            print(f"\n  {video_name}:")
            for error in result.errors:
                print(f"    ❌ {error}")
        print(f"\n  ... and {len(invalid_samples) - 20} more")


def save_report(summary: ValidationSummary, output_path: str) -> None:
    """Save validation report to a text file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("DATASET VALIDATION REPORT\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Total videos: {summary.total_videos}\n")
        f.write(f"Total audios: {summary.total_audios}\n")
        f.write(f"Valid pairs: {summary.valid_pairs}\n")
        f.write(f"Missing audio: {summary.missing_audio}\n")
        f.write(f"Invalid FPS: {summary.invalid_fps}\n")
        f.write(f"Invalid audio format: {summary.invalid_audio_format}\n\n")
        
        if summary.errors:
            f.write("Global Errors:\n")
            for error in summary.errors:
                f.write(f"  - {error}\n")
            f.write("\n")
        
        invalid_samples = [r for r in summary.results if not r.is_valid]
        if invalid_samples:
            f.write(f"Invalid Samples ({len(invalid_samples)}):\n")
            f.write("-" * 50 + "\n")
            for result in invalid_samples:
                f.write(f"\n{result.video_path}\n")
                for error in result.errors:
                    f.write(f"  - {error}\n")
    
    print(f"\n📄 Report saved to: {output_path}")


def check_ffprobe() -> bool:
    """Check if ffprobe is available."""
    try:
        result = subprocess.run(
            ['ffprobe', '-version'],
            capture_output=True,
            timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Validate Hindi lip-sync dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/validate_dataset.py --data_root data/hindi
  python scripts/validate_dataset.py --data_root data/hindi --save_report
        """
    )
    parser.add_argument(
        '--data_root',
        type=str,
        default='data/hindi',
        help='Root directory of the Hindi dataset (default: data/hindi)'
    )
    parser.add_argument(
        '--video_dir',
        type=str,
        default='videos',
        help='Subdirectory containing videos (default: videos)'
    )
    parser.add_argument(
        '--audio_dir',
        type=str,
        default='audios',
        help='Subdirectory containing audios (default: audios)'
    )
    parser.add_argument(
        '--save_report',
        action='store_true',
        help='Save detailed report to file'
    )
    parser.add_argument(
        '--report_path',
        type=str,
        default='validation_report.txt',
        help='Path for the output report (default: validation_report.txt)'
    )
    
    args = parser.parse_args()
    
    print("\n🎬 Hindi Lip-Sync Dataset Validator")
    print("=" * 50)
    
    # Check for ffprobe
    if not check_ffprobe():
        print("❌ Error: ffprobe not found!")
        print("   Please install FFmpeg and ensure it's in your PATH.")
        print("   Download from: https://ffmpeg.org/download.html")
        sys.exit(1)
    
    print(f"✅ ffprobe found")
    print(f"📂 Data root: {args.data_root}")
    
    # Run validation
    summary = validate_dataset(
        data_root=args.data_root,
        video_dir=args.video_dir,
        audio_dir=args.audio_dir
    )
    
    # Print summary
    print_summary(summary)
    
    # Save report if requested
    if args.save_report:
        save_report(summary, args.report_path)
    
    # Exit with appropriate code
    if summary.valid_pairs == summary.total_videos and summary.total_videos > 0:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == '__main__':
    main()
