"""Reconstruct the archived SA-STF initialization with explicit FP32 arithmetic."""

from contextlib import contextmanager
import math
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import sa_stf_training_framework as framework


@contextmanager
def portable_author_initialization(seed):
    """Keep the archived CPU uniform draws and leave the kit's other layers alone."""
    unet = framework.UNet

    def create_unet(*args, **kwargs):
        generator = np.random.RandomState(seed)

        def fill(tensor, bound):
            if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
                raise ValueError("The archived SA-STF initializer operates on CPU float32 parameters")
            bits = generator.randint(0, 2**32, size=tensor.numel(), dtype=np.uint32)
            values = (bits & np.uint32(2**24 - 1)).astype(np.float32)
            values *= np.float32(2**-24)
            lower = np.float32(-bound)
            # Separate the multiply and add to match the archived rounding.
            values *= np.float32(bound) - lower
            values += lower
            tensor.copy_(torch.from_numpy(values.reshape(tensor.shape)))

        def reset_using_reference(original):
            def reset(layer):
                # The normal reset advances the framework RNG for the subsequent modules.
                original(layer)
                fan_in = layer.weight.shape[1] * math.prod(layer.weight.shape[2:])
                gain = math.sqrt(2 / (1 + math.sqrt(5)**2))
                with torch.no_grad():
                    fill(layer.weight, math.sqrt(3) * (gain / math.sqrt(fan_in)))
                    if layer.bias is not None:
                        fill(layer.bias, 1 / math.sqrt(fan_in))
            return reset

        with patch.object(nn.Conv2d, "reset_parameters", reset_using_reference(nn.Conv2d.reset_parameters)), \
             patch.object(nn.Linear, "reset_parameters", reset_using_reference(nn.Linear.reset_parameters)):
            return unet(*args, **kwargs)

    with patch.object(framework, "UNet", create_unet):
        yield
