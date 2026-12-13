import hashlib
import random

import numpy as np
import torch


def request_seed(seed, stream, step, index, turn):
    key = f"{seed}:{stream}:{step}:{index}:{turn}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % (2**63 - 1)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
