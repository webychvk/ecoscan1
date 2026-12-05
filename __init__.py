"""EcoScan: identify waste items and read utility bills with a vision LLM, then verify the answer in code."""
from .backends import (AnthropicBackend, Backend, BackendError, OpenAICompatBackend,
                       ScriptedBackend, default_backend, make_backend)
from .core import analyze_image
from .lca import assess_bill, assess_item, assess_waste, grid_factor
from .schemas import BillFields, ScanResult, WasteItem, WasteReport

__version__ = "0.2.0"
__all__ = ["analyze_image", "assess_bill", "assess_item", "assess_waste", "grid_factor", "make_backend", "default_backend", "AnthropicBackend", "OpenAICompatBackend",
           "ScriptedBackend", "Backend", "BackendError", "ScanResult", "BillFields", "WasteReport", "WasteItem"]
