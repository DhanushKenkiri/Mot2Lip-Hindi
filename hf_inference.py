"""
Hugging Face Compatible Inference Script for Hindi Lip-Sync
===========================================================
Performs lip-sync inference using Wav2Lip model.
Compatible with Hugging Face Spaces and CPU execution.

Usage:
    python hf_inference.py --checkpoint checkpoints/wav2lip.pth --face input.jpg --audio hindi.wav --outfile output.mp4

CPU-only, Windows compatible.
"""

import os
import sys
import argparse
import subprocess
import tempfile
import numpy as np
import cv2
import torch
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import audio
    from models import Wav2Lip
    import face_detection
except ImportError as e:
    print(f"⚠️ Import error: {e}")
    print("   Make sure you're running from the project root directory")


# Constants
MEL_STEP_SIZE = 16
IMG_SIZE = 96


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def load_model(checkpoint_path: str, device: str = None):
    """
    Load Wav2Lip model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on (auto-detected if None)
    
    Returns:
        Loaded model in eval mode
    """
    if device is None:
        device = get_device()
    
    print(f"📦 Loading model from: {checkpoint_path}")
    print(f"   Device: {device}")
    
    model = Wav2Lip()
    
    if device == 'cuda':
        checkpoint = torch.load(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
    
    # Handle DataParallel checkpoints
    state_dict = checkpoint.get('state_dict', checkpoint)
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace('module.', '')
        new_state_dict[new_key] = v
    
    model.load_state_dict(new_state_dict)
    model = model.to(device)
    model.eval()
    
    print("   ✅ Model loaded successfully")
    return model


def load_face_frames(face_path: str, resize_factor: int = 1, max_frames: int = None):
    """
    Load face frames from image or video.
    
    Args:
        face_path: Path to face image or video
        resize_factor: Factor to resize frames by
        max_frames: Maximum number of frames to load
    
    Returns:
        Tuple of (frames list, fps, is_static)
    """
    # Check if image or video
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    is_image = Path(face_path).suffix.lower() in image_extensions
    
    if is_image:
        frame = cv2.imread(face_path)
        if frame is None:
            raise ValueError(f"Could not read image: {face_path}")
        
        if resize_factor > 1:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (w // resize_factor, h // resize_factor))
        
        return [frame], 25.0, True
    
    else:
        video = cv2.VideoCapture(face_path)
        fps = video.get(cv2.CAP_PROP_FPS) or 25.0
        
        frames = []
        while True:
            ret, frame = video.read()
            if not ret:
                break
            
            if resize_factor > 1:
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (w // resize_factor, h // resize_factor))
            
            frames.append(frame)
            
            if max_frames and len(frames) >= max_frames:
                break
        
        video.release()
        
        if not frames:
            raise ValueError(f"Could not read any frames from: {face_path}")
        
        return frames, fps, False


def detect_faces(frames: list, batch_size: int = 16, device: str = 'cpu'):
    """
    Detect faces in frames.
    
    Args:
        frames: List of frames
        batch_size: Batch size for detection
        device: Device for face detection
    
    Returns:
        List of (face_crop, coordinates) tuples
    """
    detector = face_detection.FaceAlignment(
        face_detection.LandmarksType._2D,
        flip_input=False,
        device=device
    )
    
    results = []
    
    for i in range(0, len(frames), batch_size):
        batch = frames[i:i + batch_size]
        preds = detector.get_detections_for_batch(np.array(batch))
        
        for frame, pred in zip(batch, preds):
            if pred is None:
                # Use center crop as fallback
                h, w = frame.shape[:2]
                size = min(h, w) // 2
                y1, y2 = h // 2 - size // 2, h // 2 + size // 2
                x1, x2 = w // 2 - size // 2, w // 2 + size // 2
                results.append((frame[y1:y2, x1:x2], (y1, y2, x1, x2)))
            else:
                x1, y1, x2, y2 = [int(c) for c in pred]
                # Add padding
                pad = 10
                y1 = max(0, y1 - pad)
                y2 = min(frame.shape[0], y2 + pad)
                x1 = max(0, x1)
                x2 = min(frame.shape[1], x2)
                results.append((frame[y1:y2, x1:x2], (y1, y2, x1, x2)))
    
    del detector
    return results


def get_mel_chunks(audio_path: str, fps: float):
    """
    Load audio and convert to mel spectrogram chunks.
    
    Args:
        audio_path: Path to audio file
        fps: Video FPS for synchronization
    
    Returns:
        List of mel spectrogram chunks
    """
    wav = audio.load_wav(audio_path, 16000)
    mel = audio.melspectrogram(wav)
    
    if np.isnan(mel).any():
        raise ValueError("Mel spectrogram contains NaN values")
    
    mel_chunks = []
    mel_idx_multiplier = 80.0 / fps
    
    i = 0
    while True:
        start_idx = int(i * mel_idx_multiplier)
        if start_idx + MEL_STEP_SIZE > mel.shape[1]:
            mel_chunks.append(mel[:, mel.shape[1] - MEL_STEP_SIZE:])
            break
        mel_chunks.append(mel[:, start_idx:start_idx + MEL_STEP_SIZE])
        i += 1
    
    return mel_chunks


def generate_video(
    model,
    frames: list,
    mel_chunks: list,
    face_det_results: list,
    fps: float,
    output_path: str,
    batch_size: int = 32,
    device: str = 'cpu'
):
    """
    Generate lip-synced video.
    
    Args:
        model: Wav2Lip model
        frames: Original video frames
        mel_chunks: Mel spectrogram chunks
        face_det_results: Face detection results
        fps: Output video FPS
        output_path: Path for output video
        batch_size: Inference batch size
        device: Device for inference
    """
    # Limit frames to mel chunks
    num_frames = min(len(frames), len(mel_chunks))
    frames = frames[:num_frames]
    mel_chunks = mel_chunks[:num_frames]
    
    # Create temp video writer
    h, w = frames[0].shape[:2]
    temp_video = tempfile.NamedTemporaryFile(suffix='.avi', delete=False)
    temp_video_path = temp_video.name
    temp_video.close()
    
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(temp_video_path, fourcc, fps, (w, h))
    
    # Process in batches
    img_batch, mel_batch, frame_batch, coord_batch = [], [], [], []
    
    for i, (mel, frame) in enumerate(zip(mel_chunks, frames)):
        # Get face detection result (cycle if static image)
        face_idx = 0 if len(face_det_results) == 1 else i % len(face_det_results)
        face, coords = face_det_results[face_idx]
        
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        
        img_batch.append(face)
        mel_batch.append(mel)
        frame_batch.append(frame.copy())
        coord_batch.append(coords)
        
        if len(img_batch) >= batch_size or i == len(mel_chunks) - 1:
            # Process batch
            img_batch_np = np.array(img_batch)
            mel_batch_np = np.array(mel_chunks[i - len(img_batch) + 1:i + 1])
            
            # Mask lower half
            img_masked = img_batch_np.copy()
            img_masked[:, IMG_SIZE // 2:] = 0
            
            # Concatenate masked and original
            img_batch_np = np.concatenate((img_masked, img_batch_np), axis=3) / 255.0
            mel_batch_np = mel_batch_np.reshape(len(mel_batch_np), mel_batch_np.shape[1], mel_batch_np.shape[2], 1)
            
            # Convert to tensors
            img_tensor = torch.FloatTensor(np.transpose(img_batch_np, (0, 3, 1, 2))).to(device)
            mel_tensor = torch.FloatTensor(np.transpose(mel_batch_np, (0, 3, 1, 2))).to(device)
            
            # Inference
            with torch.no_grad():
                pred = model(mel_tensor, img_tensor)
            
            pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.0
            
            # Paste predictions back
            for p, f, c in zip(pred, frame_batch, coord_batch):
                y1, y2, x1, x2 = c
                p = cv2.resize(p.astype(np.uint8), (x2 - x1, y2 - y1))
                f[y1:y2, x1:x2] = p
                out.write(f)
            
            # Reset batches
            img_batch, mel_batch, frame_batch, coord_batch = [], [], [], []
    
    out.release()
    
    # Mux audio with ffmpeg
    cmd = [
        'ffmpeg', '-y',
        '-i', temp_video_path,
        '-i', audio_path,
        '-c:v', 'libx264',
        '-c:a', 'aac',
        '-strict', 'experimental',
        '-shortest',
        output_path
    ]
    
    subprocess.run(cmd, capture_output=True, check=True)
    
    # Cleanup
    os.unlink(temp_video_path)


def run_inference(
    checkpoint_path: str,
    face_path: str,
    audio_path: str,
    output_path: str,
    batch_size: int = 32,
    resize_factor: int = 1,
    device: str = None
) -> str:
    """
    Run lip-sync inference.
    
    Args:
        checkpoint_path: Path to Wav2Lip checkpoint
        face_path: Path to face image or video
        audio_path: Path to audio file (WAV)
        output_path: Path for output video
        batch_size: Inference batch size
        resize_factor: Frame resize factor
        device: Device for inference
    
    Returns:
        Path to output video
    """
    if device is None:
        device = get_device()
    
    print(f"\n🎬 Hindi Lip-Sync Inference")
    print("=" * 50)
    
    # Validate inputs
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not os.path.exists(face_path):
        raise FileNotFoundError(f"Face file not found: {face_path}")
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    # Convert audio to WAV if needed
    global audio_path_global
    if not audio_path.lower().endswith('.wav'):
        print("   Converting audio to WAV...")
        temp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        temp_wav_path = temp_wav.name
        temp_wav.close()
        
        cmd = [
            'ffmpeg', '-y', '-i', audio_path,
            '-ar', '16000', '-ac', '1', temp_wav_path
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        audio_path = temp_wav_path
    
    audio_path_global = audio_path
    
    # Load model
    model = load_model(checkpoint_path, device)
    
    # Load face frames
    print(f"📷 Loading face from: {face_path}")
    frames, fps, is_static = load_face_frames(face_path, resize_factor)
    print(f"   Loaded {len(frames)} frames, FPS: {fps}, Static: {is_static}")
    
    # Detect faces
    print("🔍 Detecting faces...")
    if is_static:
        face_det_results = detect_faces(frames[:1], device=device)
    else:
        face_det_results = detect_faces(frames, device=device)
    print(f"   Detected faces in {len(face_det_results)} frames")
    
    # Load audio
    print(f"🔊 Loading audio from: {audio_path}")
    mel_chunks = get_mel_chunks(audio_path, fps)
    print(f"   Generated {len(mel_chunks)} mel chunks")
    
    # Generate video
    print(f"🎥 Generating lip-synced video...")
    
    # Extend frames for static image
    if is_static:
        frames = frames * len(mel_chunks)
    
    generate_video(
        model=model,
        frames=frames,
        mel_chunks=mel_chunks,
        face_det_results=face_det_results,
        fps=fps,
        output_path=output_path,
        batch_size=batch_size,
        device=device
    )
    
    print(f"\n✅ Output saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Hugging Face compatible Wav2Lip inference',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python hf_inference.py --checkpoint checkpoints/wav2lip.pth --face photo.jpg --audio speech.wav
  python hf_inference.py --checkpoint checkpoints/wav2lip_gan.pth --face video.mp4 --audio hindi.wav --outfile result.mp4
        """
    )
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to Wav2Lip checkpoint')
    parser.add_argument('--face', type=str, required=True,
                        help='Path to face image or video')
    parser.add_argument('--audio', type=str, required=True,
                        help='Path to Hindi audio file')
    parser.add_argument('--outfile', type=str, default='results/output.mp4',
                        help='Output video path (default: results/output.mp4)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Inference batch size (default: 32)')
    parser.add_argument('--resize_factor', type=int, default=1,
                        help='Frame resize factor (default: 1)')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU inference')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(os.path.dirname(args.outfile) or '.', exist_ok=True)
    
    device = 'cpu' if args.cpu else None
    
    run_inference(
        checkpoint_path=args.checkpoint,
        face_path=args.face,
        audio_path=args.audio,
        output_path=args.outfile,
        batch_size=args.batch_size,
        resize_factor=args.resize_factor,
        device=device
    )


if __name__ == '__main__':
    main()
