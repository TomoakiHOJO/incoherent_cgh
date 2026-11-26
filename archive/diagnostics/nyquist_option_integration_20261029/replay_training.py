"""Replay the old 2000-step experiments through the new public bool option."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from examples import inverseAwithtile_random_patch2 as e

HERE = ROOT / 'diagnostics' / Path(__file__).parent.name
parser=argparse.ArgumentParser();parser.add_argument('--enabled',action='store_true');a=parser.parse_args()
torch.set_num_threads(1)
off=ROOT/'outputs/spectral_regularization_inverse_20261029/zero_seed42_lambda0'
on=ROOT/'outputs/stripe_mechanism_20261029/train_endpoint_average_zero_seed42'
ref=on if a.enabled else off
c=json.loads((off/'run_config.json').read_text())
fields=dict(n='N',tile_size='TILE_SIZE',patch_size='PATCH_SIZE',pitch_metres='PITCH',wavelength_metres='WAVELENGTH',
    distance_metres='Z',pad_factor='PAD_FACTOR',bandlimit='BANDLIMIT',learning_rate='LR',
    use_learning_rate_schedule='USE_LEARNING_RATE_SCHEDULE',full_evaluation_interval='FULL_EVAL_INTERVAL')
for key,attr in fields.items():setattr(e,attr,c[key])
e.DEVICE='cpu';e.NUM_ITERS=2000;e.INITIAL_PHASE='zero';e.SEED=42
e.MASK_TYPE='soft';e.MASK_DELTA_PIXELS=8;e.BOUNDARY_WEIGHT=.5;e.NYQUIST_AVERAGE=a.enabled
e.TARGET_IMAGE_PATH=Path(c['target_image_path'])
e.OUTPUT_DIR=HERE/('replay_enabled' if a.enabled else 'replay_disabled')
e.main()
checked={}
for name in ('phase_hologram.npy','optimized_amplitude.npy','reconstructed_A.npy'):
    actual=np.load(e.OUTPUT_DIR/name);expected=np.load(ref/name)
    np.testing.assert_array_equal(actual,expected,err_msg=name)
    checked[name]=dict(bitwise_identical=True,max_absolute_difference=float(np.max(abs(actual-expected))))
for name in ('patch_history.csv','full_evaluation_history.csv'):
    assert (e.OUTPUT_DIR/name).read_bytes()==(ref/name).read_bytes(),name
    checked[name]=dict(byte_identical=True)
config=json.loads((e.OUTPUT_DIR/'run_config.json').read_text());assert config['nyquist_average'] is a.enabled
report=dict(nyquist_average=a.enabled,reference=str(ref),iterations=2000,checked=checked,
    new_option_recorded_in_run_config=True)
(HERE/('training_enabled_results.json' if a.enabled else 'training_disabled_results.json')).write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
