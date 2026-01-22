"""
CAI-Pro Integration Module for HRM (Hierarchical Reasoning Model)

This module provides integration of the HRM reasoning engine into the CAI-Pro 
framework for bug bounty, penetration testing, and security research workflows.

Key capabilities:
- Vulnerability pattern recognition
- Attack path reasoning (similar to maze solving)
- Multi-step exploit chain planning
- CTF puzzle solving
- Log/traffic anomaly detection
- Code security analysis
"""

from .security_reasoner import SecurityReasoner, SecurityReasonerConfig
from .attack_path_analyzer import AttackPathAnalyzer
from .vuln_pattern_detector import VulnerabilityPatternDetector
from .ctf_solver import CTFSolver
from .dataset_builders import (
    build_vuln_pattern_dataset,
    build_attack_path_dataset,
    build_ctf_dataset
)

__version__ = "0.1.0"
__all__ = [
    "SecurityReasoner",
    "SecurityReasonerConfig", 
    "AttackPathAnalyzer",
    "VulnerabilityPatternDetector",
    "CTFSolver",
    "build_vuln_pattern_dataset",
    "build_attack_path_dataset",
    "build_ctf_dataset"
]
