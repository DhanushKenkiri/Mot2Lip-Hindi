"""
Filelist Generator for Hindi Lip-Sync Project
==============================================
Generates train.txt and val.txt for Wav2Lip training.

Usage:
    python scripts/create_filelists.py --preprocessed_root data/hindi/preprocessed

CPU-only, Windows compatible.
"""

import os
import sys
import argparse
import random
from pathlib import Path
from typing import List, Tuple


def validate_sample(sample_dir: str) -> Tuple[bool, List[str]]:
    """
    Validate that a preprocessed sample has required files.
    
    Args:
        sample_dir: Path to the sample directory
    
    Returns:
        Tuple of (is_valid, list of issues)
    """
    issues = []
    
    # Check audio exists
    audio_path = os.path.join(sample_dir, 'audio.wav')
    if not os.path.exists(audio_path):
        issues.append("Missing audio.wav")
    
    # Check frames exist (at least one jpg file)
    jpg_files = list(Path(sample_dir).glob('*.jpg'))
    if len(jpg_files) == 0:
        issues.append("No frame images found")
    elif len(jpg_files) < 5:
        issues.append(f"Too few frames ({len(jpg_files)})")
    
    return len(issues) == 0, issues


def find_valid_samples(preprocessed_root: str) -> List[str]:
    """
    Find all valid preprocessed samples.
    
    Args:
        preprocessed_root: Root directory of preprocessed data
    
    Returns:
        List of valid sample directory paths (relative to preprocessed_root)
    """
    valid_samples = []
    invalid_count = 0
    
    preprocessed_path = Path(preprocessed_root)
    
    # Expected structure: preprocessed_root/split/video_name/
    # e.g., preprocessed_root/main/video001/
    
    # Find all directories that contain audio.wav
    for audio_file in preprocessed_path.rglob('audio.wav'):
        sample_dir = audio_file.parent
        is_valid, issues = validate_sample(str(sample_dir))
        
        if is_valid:
            # Get relative path from preprocessed_root
            rel_path = sample_dir.relative_to(preprocessed_path)
            valid_samples.append(str(rel_path))
        else:
            invalid_count += 1
    
    print(f"   Found {len(valid_samples)} valid samples")
    if invalid_count > 0:
        print(f"   Skipped {invalid_count} invalid samples")
    
    return valid_samples


def create_filelists(
    preprocessed_root: str,
    output_dir: str,
    train_ratio: float = 0.9,
    seed: int = 42
) -> None:
    """
    Create train.txt and val.txt filelists.
    
    Args:
        preprocessed_root: Root directory of preprocessed data
        output_dir: Directory to save filelists
        train_ratio: Ratio of samples for training (default 0.9)
        seed: Random seed for reproducibility
    """
    print(f"\n📁 Scanning preprocessed data: {preprocessed_root}")
    
    # Find valid samples
    samples = find_valid_samples(preprocessed_root)
    
    if not samples:
        print("❌ No valid samples found!")
        return
    
    # Shuffle with fixed seed for reproducibility
    random.seed(seed)
    random.shuffle(samples)
    
    # Split into train and val
    split_idx = int(len(samples) * train_ratio)
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]
    
    print(f"\n📊 Split Summary:")
    print(f"   Total samples: {len(samples)}")
    print(f"   Training: {len(train_samples)} ({train_ratio*100:.0f}%)")
    print(f"   Validation: {len(val_samples)} ({(1-train_ratio)*100:.0f}%)")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Write train.txt
    train_path = os.path.join(output_dir, 'train.txt')
    with open(train_path, 'w', encoding='utf-8') as f:
        for sample in train_samples:
            f.write(sample + '\n')
    print(f"\n✅ Created: {train_path}")
    
    # Write val.txt
    val_path = os.path.join(output_dir, 'val.txt')
    with open(val_path, 'w', encoding='utf-8') as f:
        for sample in val_samples:
            f.write(sample + '\n')
    print(f"✅ Created: {val_path}")
    
    # Also create a combined filelist for reference
    all_path = os.path.join(output_dir, 'all.txt')
    with open(all_path, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(sample + '\n')
    print(f"✅ Created: {all_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate train/val filelists for Wav2Lip training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/create_filelists.py --preprocessed_root data/hindi/preprocessed
  python scripts/create_filelists.py --preprocessed_root data/hindi/preprocessed --train_ratio 0.8
        """
    )
    parser.add_argument(
        '--preprocessed_root',
        type=str,
        default='data/hindi/preprocessed',
        help='Root directory of preprocessed dataset (default: data/hindi/preprocessed)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='filelists/hindi',
        help='Directory to save filelists (default: filelists/hindi)'
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=0.9,
        help='Ratio of samples for training (default: 0.9)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    print("\n🎬 Hindi Lip-Sync Filelist Generator")
    print("=" * 50)
    
    # Check preprocessed directory exists
    if not os.path.exists(args.preprocessed_root):
        print(f"❌ Error: Preprocessed directory not found: {args.preprocessed_root}")
        print("   Please run preprocessing first.")
        sys.exit(1)
    
    # Create filelists
    create_filelists(
        preprocessed_root=args.preprocessed_root,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        seed=args.seed
    )
    
    print("\n✅ Filelist generation complete!")
    print(f"   Use these files with wav2lip_train.py:")
    print(f"   --data_root {args.preprocessed_root}")
    print(f"   --filelist {os.path.join(args.output_dir, 'train.txt')}")


if __name__ == '__main__':
    main()
