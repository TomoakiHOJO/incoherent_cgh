"""Output origins for full, partial and grid-aligned patches."""

import random

import torch


def sample_inside_patch(
    field_size: int,
    patch_size: int,
    generator: random.Random,
) -> tuple[int, int]:
    """Uniformly sample a valid patch origin independently on both axes."""
    if patch_size <= 0 or patch_size > field_size:
        raise ValueError("patch_size must be in [1, field_size]")
    maximum = field_size - patch_size
    return generator.randint(0, maximum), generator.randint(0, maximum)


def sample_overlapping_patch(
    field_size: int,
    patch_size: int,
    generator: random.Random,
) -> tuple[int, int]:
    """Uniformly select an integer origin with at least one valid pixel."""
    if patch_size <= 0 or patch_size > field_size:
        raise ValueError("patch_size must be in [1, field_size]")
    minimum, maximum = 1 - patch_size, field_size - 1
    return (generator.randint(minimum, maximum),
            generator.randint(minimum, maximum))


def sample_grid_patch(
    field_size: int,
    patch_size: int,
    generator: random.Random,
) -> tuple[int, int]:
    """Uniformly select one non-overlapping grid-aligned output tile."""
    if patch_size <= 0 or field_size % patch_size != 0:
        raise ValueError("patch_size must be positive and divide field_size")
    tiles_per_axis = field_size // patch_size
    tile_index = generator.randrange(tiles_per_axis**2)
    tile_row, tile_column = divmod(tile_index, tiles_per_axis)
    return tile_row * patch_size, tile_column * patch_size


def sample_screen_patches(args, labels, generator):
    """全波面・2回の伝播で共通の出力原点を選ぶ。パッチ乱数は照明と分離。"""
    patches={}
    for label in labels:
        if patches and args.shared_patch_origin:
            patches[label]=next(iter(patches.values()))
        elif args.patch_sampling == 'grid':
            values=torch.randint(args.size//args.tile_size,(2,),generator=generator)
            patches[label]=tuple(int(value)*args.tile_size for value in values)
        else:
            values=torch.randint(1-args.tile_size,args.size,(2,),generator=generator)
            patches[label]=tuple(int(value) for value in values)
    return patches
