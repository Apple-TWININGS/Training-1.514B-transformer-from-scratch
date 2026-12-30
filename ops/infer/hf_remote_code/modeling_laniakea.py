# -*- coding: utf-8 -*-
"""Laniakea model wrapper around the Qwen3-compatible implementation.

Only the config/model identifiers differ from Qwen3; the state-dict keys and
forward pass are inherited unchanged.  Intended for loading with
``AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)``.
"""
from transformers import Qwen3ForCausalLM

from .configuration_laniakea import LaniakeaConfig


class LaniakeaForCausalLM(Qwen3ForCausalLM):
    config_class = LaniakeaConfig
