"""Frozen validation of one projected/fine-tuned arrival-aware controller."""
import train_multidemand as base
from train_multidemand import run_validation as original_validation
from .state import Agent,Environment


def run_validation(arguments):
    base.Agent=Agent;base.Environment=Environment
    return original_validation(arguments)
