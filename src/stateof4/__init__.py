"""Stateof4: experimental temporal states and optional vision inference."""
from .states import State, TemporalState, AND, OR, NOT, XOR
from .gate import TemporalGate, GateResult
from .torch_adapter import TorchPatchEncoder, EncodedFrame
from .information import InformationExtractor, TemporalEvent, FrameObservation
from .llm_adapter import LLMAdapter, LLMContext
from .tensor_adapter import TensorAdapter, TemporalTensor
from .temporal_attention import TemporalAttention, AttentionFrame, PackedTemporalAttention
from .adaptive_attention import AdaptiveTemporalAttention, AdaptiveAttentionPolicy, AdaptiveAttentionFrame
from .torch_native import TorchTemporalGate, TorchGateResult, TorchNativePatchEncoder
from .timed_attention import TemporalModeController, TimedAdaptiveTemporalAttention, TimedAttentionFrame, ModeDecision
from .contextual_attention import ContextualTemporalAttention, ContextualAttentionFrame

from .compiled_gate import CompiledTorchTemporalGate
from .eventful_policy import FourStateTokenPolicy, SharedFourStateTokenPolicy

__version__ = "0.5.0.dev0"
__all__ = ["State", "TemporalState", "AND", "OR", "NOT", "XOR", "TemporalGate", "GateResult", "TorchPatchEncoder", "EncodedFrame", "InformationExtractor", "TemporalEvent", "FrameObservation", "LLMAdapter", "LLMContext", "TensorAdapter", "TemporalTensor", "TemporalAttention", "AttentionFrame", "AdaptiveTemporalAttention", "AdaptiveAttentionPolicy", "AdaptiveAttentionFrame", "TorchTemporalGate", "TorchGateResult", "TorchNativePatchEncoder", "TemporalModeController", "TimedAdaptiveTemporalAttention", "TimedAttentionFrame", "ModeDecision", "ContextualTemporalAttention", "ContextualAttentionFrame", "PackedTemporalAttention", "CompiledTorchTemporalGate", "FourStateTokenPolicy", "SharedFourStateTokenPolicy"]
