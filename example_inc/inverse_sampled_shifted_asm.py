"""スクリーンの出力パッチを確率的に選ぶ逆問題。距離表記はZh, Z1, Z2。"""
import argparse
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from optics.incoherent_experiment import add_inverse_arguments, validate_inverse_arguments, run_inverse

# Zh: 振幅面→位相面。Z1/Z2: 位相面→各スクリーン。Z2=Noneで1面。
Zh = 0.03
Z1 = 0.05
Z2 = None
# 各スクリーンの目標画像はここで変更する。画像2はZ2が有効な場合だけ使用。
TARGET_IMAGE_PATH_Z1 = PROJECT_ROOT / 'data' / 'targets' / 'pepper.tiff'
TARGET_IMAGE_PATH_Z2 = PROJECT_ROOT / 'data' / 'targets' / 'mandrill.tiff'
METHOD_ZH = 'asm'
METHOD_Z1 = 'sampled_shifted'
METHOD_Z2 = 'sampled_shifted'
TILE = 64


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_inverse_arguments(parser, PROJECT_ROOT)
    parser.set_defaults(target=TARGET_IMAGE_PATH_Z1,zh=Zh,z1=Z1,z2=Z2,method_zh=METHOD_ZH,method_z1=METHOD_Z1,
                        method_z2=METHOD_Z2,tile_size=TILE,gradient_mode='recompute',
                        eval_batch_size=1,full_eval_interval=100)
    args = parser.parse_args(argv)
    if args.z2 is not None and args.target2 is None:
        args.target2 = TARGET_IMAGE_PATH_Z2
    validate_inverse_arguments(parser, args)
    return args


def run(args):
    return run_inverse(args, PROJECT_ROOT, __file__)


def main(argv=None):
    return run(parse_args(argv))


if __name__ == '__main__':
    main()
