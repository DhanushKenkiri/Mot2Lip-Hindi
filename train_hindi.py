"""
Hindi Lip-Sync Training Wrapper
===============================
Wrapper script for training Wav2Lip on Hindi dataset.
Designed for Google Colab / Kaggle execution.

This script does NOT modify the model architecture.
It wraps wav2lip_train.py with Hindi-specific defaults.

Usage:
    python train_hindi.py --data_root data/hindi/preprocessed --checkpoint_dir checkpoints/hindi

For Colab:
    !python train_hindi.py --data_root /content/data --checkpoint_dir /content/checkpoints
"""

import os
import sys
import argparse
import subprocess
from datetime import datetime
from pathlib import Path


def check_prerequisites() -> bool:
    """Check that all prerequisites are met."""
    issues = []
    
    # Check wav2lip_train.py exists
    if not os.path.exists('wav2lip_train.py'):
        issues.append("wav2lip_train.py not found in current directory")
    
    # Check for face detection model
    sfd_path = 'face_detection/detection/sfd/s3fd.pth'
    if not os.path.exists(sfd_path):
        issues.append(f"Face detection model not found: {sfd_path}")
    
    if issues:
        print("❌ Prerequisites check failed:")
        for issue in issues:
            print(f"   - {issue}")
        return False
    
    return True


def check_data(data_root: str, filelist: str) -> bool:
    """Check that data and filelist exist."""
    issues = []
    
    if not os.path.exists(data_root):
        issues.append(f"Data root not found: {data_root}")
    
    if not os.path.exists(filelist):
        issues.append(f"Filelist not found: {filelist}")
    else:
        # Check filelist has content
        with open(filelist, 'r') as f:
            lines = f.readlines()
        if len(lines) == 0:
            issues.append(f"Filelist is empty: {filelist}")
        else:
            print(f"   Found {len(lines)} samples in filelist")
    
    if issues:
        print("❌ Data check failed:")
        for issue in issues:
            print(f"   - {issue}")
        return False
    
    return True


def find_latest_checkpoint(checkpoint_dir: str) -> str:
    """Find the latest checkpoint in directory."""
    if not os.path.exists(checkpoint_dir):
        return None
    
    checkpoints = list(Path(checkpoint_dir).glob('*.pth'))
    if not checkpoints:
        return None
    
    # Sort by modification time
    checkpoints.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return str(checkpoints[0])


def train(args) -> None:
    """Run training with specified arguments."""
    
    # Build command
    cmd = [
        sys.executable,  # Use same Python interpreter
        'wav2lip_train.py',
        '--data_root', args.data_root,
        '--checkpoint_dir', args.checkpoint_dir,
    ]
    
    # Add optional arguments
    if args.syncnet_checkpoint:
        cmd.extend(['--syncnet_checkpoint_path', args.syncnet_checkpoint])
    
    if args.checkpoint:
        cmd.extend(['--checkpoint_path', args.checkpoint])
    
    # Training hyperparameters
    cmd.extend(['--batch_size', str(args.batch_size)])
    cmd.extend(['--nepochs', str(args.epochs)])
    
    print(f"\n🚀 Starting training...")
    print(f"   Command: {' '.join(cmd)}")
    print("-" * 50)
    
    # Run training
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        # Stream output
        for line in iter(process.stdout.readline, ''):
            print(line, end='')
        
        process.wait()
        
        if process.returncode == 0:
            print("\n✅ Training completed successfully!")
        else:
            print(f"\n❌ Training failed with return code: {process.returncode}")
            sys.exit(process.returncode)
            
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
        process.terminate()
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Training error: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='Train Wav2Lip on Hindi dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start fresh training
  python train_hindi.py --data_root data/hindi/preprocessed

  # Resume from checkpoint
  python train_hindi.py --data_root data/hindi/preprocessed --resume

  # Colab training
  !python train_hindi.py --data_root /content/data --checkpoint_dir /content/checkpoints --batch_size 8
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--data_root',
        type=str,
        default='data/hindi/preprocessed',
        help='Root directory of preprocessed Hindi dataset'
    )
    
    # Checkpoint arguments
    parser.add_argument(
        '--checkpoint_dir',
        type=str,
        default='checkpoints/hindi',
        help='Directory to save checkpoints (default: checkpoints/hindi)'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from latest checkpoint in checkpoint_dir'
    )
    parser.add_argument(
        '--syncnet_checkpoint',
        type=str,
        default=None,
        help='Path to SyncNet checkpoint for discriminator'
    )
    
    # Training hyperparameters
    parser.add_argument(
        '--batch_size',
        type=int,
        default=16,
        help='Training batch size (default: 16, reduce for low VRAM)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=200,
        help='Number of training epochs (default: 200)'
    )
    
    # Filelist
    parser.add_argument(
        '--filelist',
        type=str,
        default='filelists/hindi/train.txt',
        help='Path to training filelist'
    )
    
    args = parser.parse_args()
    
    print("\n🎬 Hindi Lip-Sync Training Wrapper")
    print("=" * 50)
    print(f"   Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Check prerequisites
    print("\n📋 Checking prerequisites...")
    if not check_prerequisites():
        sys.exit(1)
    print("   ✅ Prerequisites OK")
    
    # Check data
    print("\n📂 Checking data...")
    if not check_data(args.data_root, args.filelist):
        sys.exit(1)
    print("   ✅ Data OK")
    
    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # Handle resume
    if args.resume and not args.checkpoint:
        latest = find_latest_checkpoint(args.checkpoint_dir)
        if latest:
            args.checkpoint = latest
            print(f"\n📂 Resuming from: {latest}")
        else:
            print("\n⚠️ No checkpoint found, starting fresh")
    
    # Print configuration
    print("\n⚙️ Training Configuration:")
    print(f"   Data root: {args.data_root}")
    print(f"   Checkpoint dir: {args.checkpoint_dir}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Epochs: {args.epochs}")
    if args.checkpoint:
        print(f"   Resume from: {args.checkpoint}")
    if args.syncnet_checkpoint:
        print(f"   SyncNet: {args.syncnet_checkpoint}")
    
    # Run training
    train(args)


if __name__ == '__main__':
    main()
