"""
Quick GFPGAN test — run this first before touching Main.py
If it works, GFPGAN is usable on your machine.
If it hangs after "Loading model...", kill it and use OpenCV instead.
"""
import os
import sys
import signal

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GFPGAN_MODEL_PATH = os.path.join(SCRIPT_DIR, 'gfpgan_models')
MODEL_FILE = os.path.join(GFPGAN_MODEL_PATH, 'GFPGANv1.4.pth')
TEST_IMAGE = os.path.join(SCRIPT_DIR, 'ac.png')
OUTPUT_IMAGE = os.path.join(SCRIPT_DIR, 'ac_restored.png')


def timeout_handler(signum, frame):
    print('\nTIMEOUT — GFPGAN took too long. Not usable on this CPU.')
    print('Go with OpenCV aging instead.')
    sys.exit(1)


# Set 60 second timeout
signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(60)

print('Step 1: Importing GFPGAN...')
try:
    from gfpgan import GFPGANer
    print('       OK')
except ImportError:
    print('       FAILED — run: pip install gfpgan')
    sys.exit(1)

print('Step 2: Loading model (upscale=1, lightweight)...')
try:
    restorer = GFPGANer(
        model_path=MODEL_FILE,
        upscale=1,              # lighter than upscale=2
        arch='clean',
        channel_multiplier=2,
        bg_upsampler=None,
    )
    print('       OK')
except Exception as e:
    print(f'       FAILED: {e}')
    sys.exit(1)

print('Step 3: Restoring face...')
import cv2
img = cv2.imread(TEST_IMAGE)
if img is None:
    print(f'       Could not read {TEST_IMAGE}')
    sys.exit(1)

try:
    _, _, restored = restorer.enhance(
        img,
        has_aligned=False,
        only_center_face=True,
        paste_back=True,
    )
    cv2.imwrite(OUTPUT_IMAGE, restored)
    print(f'       OK — saved to {OUTPUT_IMAGE}')
except Exception as e:
    print(f'       FAILED: {e}')
    sys.exit(1)

signal.alarm(0)  # cancel timeout
print('\nGFPGAN WORKS on your machine!')
print(f'Restored image: {OUTPUT_IMAGE}')