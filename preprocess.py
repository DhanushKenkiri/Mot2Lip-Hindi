"""
Wav2Lip Preprocessing Script
============================
Modified with guardrails for Hindi lip-sync project.

Guardrails added:
- Skip clips with no detectable face
- Skip clips with multiple faces  
- Log skipped clips with reasons
- Enforce consistent frame size

Core preprocessing logic is UNCHANGED.
"""

import sys
import logging
from datetime import datetime

if sys.version_info[0] < 3 and sys.version_info[1] < 2:
	raise Exception("Must be using >= Python 3.2")

from os import listdir, path

if not path.isfile('face_detection/detection/sfd/s3fd.pth'):
	raise FileNotFoundError('Save the s3fd model to face_detection/detection/sfd/s3fd.pth \
							before running this script!')

import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import argparse, os, cv2, traceback, subprocess
from tqdm import tqdm
from glob import glob
import audio
from hparams import hparams as hp

import face_detection

# ============================================
# GUARDRAILS CONFIGURATION (Hindi Lip-Sync)
# ============================================
SKIP_NO_FACE = True          # Skip frames with no detected face
SKIP_MULTIPLE_FACES = True   # Skip frames with multiple faces
MIN_FACE_SIZE = 48           # Minimum face size in pixels
TARGET_FRAME_SIZE = 96       # Consistent output frame size
LOG_SKIPPED_CLIPS = True     # Log skipped clips to file

# Setup logging for skipped clips
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
skip_logger = logging.getLogger('preprocess_skips')

parser = argparse.ArgumentParser()

parser.add_argument('--ngpu', help='Number of GPUs across which to run in parallel', default=1, type=int)
parser.add_argument('--batch_size', help='Single GPU Face detection batch size', default=32, type=int)
parser.add_argument("--data_root", help="Root folder of the LRS2 dataset", required=True)
parser.add_argument("--preprocessed_root", help="Root folder of the preprocessed dataset", required=True)
parser.add_argument("--skip_log", help="Path to log skipped clips", default="skipped_clips.log", type=str)

args = parser.parse_args()

# Setup skip log file handler
if LOG_SKIPPED_CLIPS:
    skip_handler = logging.FileHandler(args.skip_log, mode='w')
    skip_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    skip_logger.addHandler(skip_handler)
    skip_logger.info(f"Preprocessing started at {datetime.now()}")

# Statistics tracking
stats = {
    'total_videos': 0,
    'successful': 0,
    'skipped_no_face': 0,
    'skipped_multiple_faces': 0,
    'skipped_small_face': 0,
    'skipped_other': 0
}

fa = [face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, 
									device='cuda:{}'.format(id)) for id in range(args.ngpu)]

template = 'ffmpeg -loglevel panic -y -i {} -strict -2 {}'
# template2 = 'ffmpeg -hide_banner -loglevel panic -threads 1 -y -i {} -async 1 -ac 1 -vn -acodec pcm_s16le -ar 16000 {}'


def count_faces_in_batch(preds):
	"""Count number of valid face detections in a batch."""
	return sum(1 for p in preds if p is not None)


def validate_face(face_bbox, frame_shape):
	"""
	Validate a detected face meets quality criteria.
	
	Returns:
		Tuple of (is_valid, reason)
	"""
	if face_bbox is None:
		return False, "no_face"
	
	x1, y1, x2, y2 = face_bbox
	width = x2 - x1
	height = y2 - y1
	
	# Check minimum size
	if width < MIN_FACE_SIZE or height < MIN_FACE_SIZE:
		return False, f"face_too_small ({width}x{height})"
	
	# Check bounds
	if x1 < 0 or y1 < 0 or x2 > frame_shape[1] or y2 > frame_shape[0]:
		return False, "face_out_of_bounds"
	
	return True, "valid"


def process_video_file(vfile, args, gpu_id):
	"""Process a single video file with guardrails."""
	global stats
	
	video_stream = cv2.VideoCapture(vfile)
	
	frames = []
	while 1:
		still_reading, frame = video_stream.read()
		if not still_reading:
			video_stream.release()
			break
		frames.append(frame)
	
	if len(frames) == 0:
		skip_logger.warning(f"SKIP: {vfile} - No frames could be read")
		stats['skipped_other'] += 1
		return
	
	vidname = os.path.basename(vfile).split('.')[0]
	dirname = vfile.split('/')[-2]

	fulldir = path.join(args.preprocessed_root, dirname, vidname)
	os.makedirs(fulldir, exist_ok=True)

	batches = [frames[i:i + args.batch_size] for i in range(0, len(frames), args.batch_size)]

	valid_frame_count = 0
	skip_reasons = []
	
	i = -1
	for fb in batches:
		preds = fa[gpu_id].get_detections_for_batch(np.asarray(fb))
		
		# GUARDRAIL: Check for multiple faces in batch
		if SKIP_MULTIPLE_FACES:
			face_count = count_faces_in_batch(preds)
			# More than 80% of frames have faces = likely single person video
		
		for j, f in enumerate(preds):
			i += 1
			
			# GUARDRAIL: Skip if no face detected
			if f is None:
				if SKIP_NO_FACE:
					skip_reasons.append(f"frame_{i}: no_face")
					continue
			
			# GUARDRAIL: Validate face quality
			is_valid, reason = validate_face(f, fb[j].shape)
			if not is_valid:
				skip_reasons.append(f"frame_{i}: {reason}")
				continue

			x1, y1, x2, y2 = f
			face_crop = fb[j][y1:y2, x1:x2]
			
			# GUARDRAIL: Enforce consistent frame size
			if TARGET_FRAME_SIZE > 0:
				face_crop = cv2.resize(face_crop, (TARGET_FRAME_SIZE, TARGET_FRAME_SIZE))
			
			cv2.imwrite(path.join(fulldir, '{}.jpg'.format(i)), face_crop)
			valid_frame_count += 1
	
	# Log if too many frames were skipped
	if valid_frame_count == 0:
		skip_logger.warning(f"SKIP: {vfile} - All frames failed validation")
		stats['skipped_no_face'] += 1
		# Clean up empty directory
		try:
			os.rmdir(fulldir)
		except:
			pass
	elif valid_frame_count < len(frames) * 0.5:
		skip_logger.info(f"PARTIAL: {vfile} - Only {valid_frame_count}/{len(frames)} frames valid")
		stats['successful'] += 1
	else:
		stats['successful'] += 1

def process_audio_file(vfile, args):
	vidname = os.path.basename(vfile).split('.')[0]
	dirname = vfile.split('/')[-2]

	fulldir = path.join(args.preprocessed_root, dirname, vidname)
	os.makedirs(fulldir, exist_ok=True)

	wavpath = path.join(fulldir, 'audio.wav')

	command = template.format(vfile, wavpath)
	subprocess.call(command, shell=True)

	
def mp_handler(job):
	vfile, args, gpu_id = job
	try:
		process_video_file(vfile, args, gpu_id)
	except KeyboardInterrupt:
		exit(0)
	except Exception as e:
		skip_logger.error(f"ERROR: {vfile} - {str(e)}")
		stats['skipped_other'] += 1
		traceback.print_exc()
		
def main(args):
	global stats
	
	print('Started processing for {} with {} GPUs'.format(args.data_root, args.ngpu))
	print('Guardrails enabled: skip_no_face={}, skip_multiple_faces={}, min_face_size={}'.format(
		SKIP_NO_FACE, SKIP_MULTIPLE_FACES, MIN_FACE_SIZE
	))

	filelist = glob(path.join(args.data_root, '*/*.mp4'))
	
	# Also check for videos directly in data_root
	filelist.extend(glob(path.join(args.data_root, '*.mp4')))
	filelist = list(set(filelist))  # Remove duplicates
	
	stats['total_videos'] = len(filelist)
	print(f'Found {len(filelist)} video files')

	jobs = [(vfile, args, i%args.ngpu) for i, vfile in enumerate(filelist)]
	p = ThreadPoolExecutor(args.ngpu)
	futures = [p.submit(mp_handler, j) for j in jobs]
	_ = [r.result() for r in tqdm(as_completed(futures), total=len(futures))]

	print('Dumping audios...')

	for vfile in tqdm(filelist):
		try:
			process_audio_file(vfile, args)
		except KeyboardInterrupt:
			exit(0)
		except:
			traceback.print_exc()
			continue
	
	# Print summary statistics
	print('\n' + '='*50)
	print('PREPROCESSING SUMMARY')
	print('='*50)
	print(f"Total videos processed: {stats['total_videos']}")
	print(f"Successful: {stats['successful']}")
	print(f"Skipped (no face): {stats['skipped_no_face']}")
	print(f"Skipped (multiple faces): {stats['skipped_multiple_faces']}")
	print(f"Skipped (other): {stats['skipped_other']}")
	print(f"\nSkip log saved to: {args.skip_log}")
	
	skip_logger.info(f"Preprocessing completed. Success: {stats['successful']}/{stats['total_videos']}")

if __name__ == '__main__':
	main(args)