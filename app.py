"""
Gradio App for Hindi Lip-Sync (Hugging Face Spaces)
====================================================
Web interface for Wav2Lip Hindi lip-sync model.

Usage:
    python app.py

For Hugging Face Spaces, this file will be auto-detected.
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path

import gradio as gr

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Default checkpoint path (can be overridden by HF_CHECKPOINT env var)
DEFAULT_CHECKPOINT = os.environ.get(
    'HF_CHECKPOINT',
    'checkpoints/wav2lip.pth'
)


def check_dependencies():
    """Check if all dependencies are available."""
    missing = []
    
    try:
        import torch
    except ImportError:
        missing.append('torch')
    
    try:
        import cv2
    except ImportError:
        missing.append('opencv-python')
    
    try:
        import numpy
    except ImportError:
        missing.append('numpy')
    
    return missing


def lip_sync(face_input, audio_input, progress=gr.Progress()):
    """
    Main lip-sync function for Gradio interface.
    
    Args:
        face_input: Face image or video file path
        audio_input: Hindi audio file path
        progress: Gradio progress tracker
    
    Returns:
        Path to output video
    """
    # Validate inputs
    if face_input is None:
        raise gr.Error("Please upload a face image or video")
    if audio_input is None:
        raise gr.Error("Please upload a Hindi audio file")
    
    # Check checkpoint exists
    if not os.path.exists(DEFAULT_CHECKPOINT):
        raise gr.Error(f"Model checkpoint not found: {DEFAULT_CHECKPOINT}")
    
    progress(0.1, desc="Loading model...")
    
    try:
        from hf_inference import run_inference
    except ImportError as e:
        raise gr.Error(f"Could not import inference module: {e}")
    
    # Create temp output file
    output_dir = tempfile.mkdtemp()
    output_path = os.path.join(output_dir, "output.mp4")
    
    try:
        progress(0.3, desc="Processing face...")
        progress(0.5, desc="Processing audio...")
        progress(0.7, desc="Generating lip-sync...")
        
        # Run inference
        result_path = run_inference(
            checkpoint_path=DEFAULT_CHECKPOINT,
            face_path=face_input,
            audio_path=audio_input,
            output_path=output_path,
            batch_size=16,  # Lower batch size for Spaces
            device='cpu'  # Force CPU for Spaces compatibility
        )
        
        progress(1.0, desc="Complete!")
        
        return result_path
        
    except Exception as e:
        # Cleanup on error
        shutil.rmtree(output_dir, ignore_errors=True)
        raise gr.Error(f"Inference failed: {str(e)}")


def create_demo():
    """Create Gradio demo interface."""
    
    # Check dependencies
    missing = check_dependencies()
    if missing:
        print(f"⚠️ Missing dependencies: {missing}")
    
    # Custom CSS
    css = """
    .gradio-container {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .gr-button-primary {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    """
    
    # Create interface
    with gr.Blocks(css=css, title="Hindi Lip-Sync") as demo:
        gr.Markdown(
            """
            # 🎬 Hindi Lip-Sync AI
            
            Upload a face image/video and Hindi audio to generate lip-synced video.
            
            **Based on Wav2Lip** | **Optimized for Hindi Speech**
            """
        )
        
        with gr.Row():
            with gr.Column():
                face_input = gr.File(
                    label="📷 Face (Image or Video)",
                    file_types=["image", "video"],
                    type="filepath"
                )
                gr.Markdown("*Supported: JPG, PNG, MP4, AVI*")
                
                audio_input = gr.Audio(
                    label="🔊 Hindi Audio",
                    type="filepath",
                    sources=["upload", "microphone"]
                )
                gr.Markdown("*Supported: WAV, MP3 (16kHz recommended)*")
                
                submit_btn = gr.Button(
                    "🎬 Generate Lip-Sync",
                    variant="primary",
                    size="lg"
                )
            
            with gr.Column():
                output_video = gr.Video(
                    label="🎥 Output Video",
                    format="mp4"
                )
        
        # Examples (if available)
        example_dir = "examples"
        if os.path.exists(example_dir):
            gr.Examples(
                examples=[
                    [os.path.join(example_dir, "face.jpg"), 
                     os.path.join(example_dir, "audio.wav")]
                ],
                inputs=[face_input, audio_input],
                outputs=output_video,
                fn=lip_sync,
                cache_examples=False
            )
        
        # Usage notes
        gr.Markdown(
            """
            ---
            ### 📝 Tips for Best Results
            
            1. **Face**: Use a clear, front-facing photo or video
            2. **Audio**: Use clear Hindi speech (16kHz WAV recommended)
            3. **Duration**: Shorter clips process faster
            4. **Quality**: Higher resolution faces give better results
            
            ### ⚠️ Ethical Use
            
            This model is for **educational and creative purposes only**.
            Do not use for:
            - Creating misleading content
            - Impersonation without consent
            - Any illegal or harmful purposes
            
            ---
            *Model: Wav2Lip (Hindi Fine-tuned) | 
            [GitHub](https://github.com/Rudrabha/Wav2Lip)*
            """
        )
        
        # Connect button
        submit_btn.click(
            fn=lip_sync,
            inputs=[face_input, audio_input],
            outputs=output_video,
            api_name="lip_sync"
        )
    
    return demo


# Create and launch demo
demo = create_demo()

if __name__ == "__main__":
    # Launch with share=True for Colab, False for local
    is_colab = 'google.colab' in sys.modules
    is_spaces = os.environ.get('SPACE_ID') is not None
    
    if is_spaces:
        # Hugging Face Spaces configuration
        demo.launch()
    elif is_colab:
        # Google Colab configuration
        demo.launch(share=True, debug=True)
    else:
        # Local configuration
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            debug=True
        )
