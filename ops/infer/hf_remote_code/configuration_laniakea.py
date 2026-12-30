# -*- coding: utf-8 -*-
"""Laniakea configuration wrapper.

The weights follow the Qwen3 transformer layout, but the Hub repo uses a
project-specific ``model_type`` ("laniakea") so Hugging Face does not attach an
automatic Qwen3 tag.  Loading requires ``trust_remote_code=True``.
"""
from transformers import Qwen3Config


class LaniakeaConfig(Qwen3Config):
    model_type = "laniakea"
