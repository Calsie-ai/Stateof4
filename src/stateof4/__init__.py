"""Stateof4: experimental temporal states and optional vision inference."""
from .states import State, TemporalState, AND, OR, NOT, XOR
from .gate import TemporalGate, GateResult
from .torch_adapter import TorchPatchEncoder, EncodedFrame

__version__ = "0.3.0"
__all__ = ["State", "TemporalState", "AND", "OR", "NOT", "XOR", "TemporalGate", "GateResult", "TorchPatchEncoder", "EncodedFrame"]
