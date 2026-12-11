# Copyright (c) OpenMMLab. All rights reserved.
"""Integer codes shared by the preference dataset, the pack transform and the head."""

# What a box in ``instances`` is.
ROLE_FINAL = 0  # approved box: SFT target, and the chosen side of its pairs
ROLE_REJECTED = 1  # AI box the human turned down
ROLE_IGNORE = 2  # undecided box: no loss around it

# Preference pair types.
PAIR_EDIT = 0  # chosen = final box, rejected = AI box (same object, different geometry)
PAIR_DELETE = 1  # chosen = background, rejected = AI box
PAIR_ADD = 2  # chosen = final box, rejected = background
PAIR_RELABEL = 3  # same box, chosen class vs rejected class
PAIR_TYPES = {'edit': PAIR_EDIT, 'delete': PAIR_DELETE, 'add': PAIR_ADD, 'relabel': PAIR_RELABEL}
PAIR_NAMES = {v: k for k, v in PAIR_TYPES.items()}

# ``ignored_instances.kinds``: how background points inside the box are weighted.
KIND_IGNORE = 0
KIND_DELETED = 1
