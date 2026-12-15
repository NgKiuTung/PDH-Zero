"""PDH research code: explicit hardware contracts, never relabel a 4080 as a 5090."""
from pathlib import Path

from pdh_v2.table.infra_io import read_json

PROFILE_NAMES = ('rtx5090', 'rtx4080-super')


def target_spec(profile: str = 'rtx5090') -> dict:
    """Return the pinned runtime and GPU identity for a requested acceptance profile."""
    if profile not in PROFILE_NAMES:
        raise ValueError('model1.unknown_target_profile:' + profile)
    resource = read_json(Path(__file__).parents[1] / 'resources/model1.json')
    return resource['target'] if profile == 'rtx5090' else resource['targets'][profile]
