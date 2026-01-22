"""
Security Reasoner - Core HRM wrapper for security applications.

The HRM architecture is particularly suited for security reasoning because:
1. Hierarchical processing mirrors how attackers think (high-level strategy + low-level tactics)
2. Adaptive computation time allows deep analysis of complex vulnerabilities
3. Pattern recognition capabilities for vulnerability signatures
4. Sequential reasoning for multi-step exploits
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import os

import torch
import torch.nn.functional as F
from pydantic import BaseModel

# Import HRM model
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.hrm.hrm_act_v1 import (
    HierarchicalReasoningModel_ACTV1,
    HierarchicalReasoningModel_ACTV1Config,
    HierarchicalReasoningModel_ACTV1Carry
)
from utils.functions import load_model_class


class SecurityTaskType(Enum):
    """Types of security reasoning tasks."""
    VULN_DETECTION = "vulnerability_detection"
    ATTACK_PATH = "attack_path_analysis"
    EXPLOIT_CHAIN = "exploit_chain_reasoning"
    CTF_PUZZLE = "ctf_puzzle_solving"
    LOG_ANOMALY = "log_anomaly_detection"
    CODE_REVIEW = "security_code_review"


class SecurityReasonerConfig(BaseModel):
    """Configuration for SecurityReasoner."""
    
    # Model architecture (inherited from HRM)
    hidden_size: int = 384
    num_heads: int = 6
    H_layers: int = 2
    L_layers: int = 2
    H_cycles: int = 4
    L_cycles: int = 4
    expansion: float = 2.0
    
    # Halting configuration
    halt_max_steps: int = 16
    halt_exploration_prob: float = 0.1
    
    # Security-specific settings
    max_seq_len: int = 1024
    vocab_size: int = 256  # Byte-level for security analysis
    puzzle_emb_ndim: int = 1024
    
    # Position encoding
    pos_encodings: str = "rope"
    rope_theta: float = 10000.0
    
    # Precision
    forward_dtype: str = "bfloat16"


@dataclass
class SecurityAnalysisResult:
    """Result of security analysis."""
    task_type: SecurityTaskType
    predictions: torch.Tensor
    confidence_scores: torch.Tensor
    reasoning_steps: int
    halt_decision: bool
    raw_logits: Optional[torch.Tensor] = None
    attack_path: Optional[List[str]] = None
    vulnerabilities: Optional[List[Dict[str, Any]]] = None


class SecurityReasoner:
    """
    HRM-based security reasoning engine for CAI-Pro integration.
    
    This class wraps the Hierarchical Reasoning Model and provides
    security-focused APIs for various pentest/bug bounty tasks.
    
    Example usage:
    ```python
    # Initialize reasoner
    config = SecurityReasonerConfig(
        hidden_size=384,
        halt_max_steps=16
    )
    reasoner = SecurityReasoner(config)
    
    # Load pretrained checkpoint
    reasoner.load_checkpoint("path/to/security_checkpoint")
    
    # Analyze code for vulnerabilities
    result = reasoner.analyze(
        input_data=encoded_code,
        task_type=SecurityTaskType.VULN_DETECTION
    )
    
    print(f"Found {len(result.vulnerabilities)} potential vulnerabilities")
    ```
    """
    
    def __init__(
        self,
        config: SecurityReasonerConfig,
        device: str = "cuda",
        compile_model: bool = True
    ):
        self.config = config
        self.device = device
        self.compile_model = compile_model
        
        self.model = None
        self._initialized = False
        
    def initialize(self, num_puzzle_identifiers: int = 1000) -> None:
        """Initialize the HRM model."""
        model_config = {
            "batch_size": 1,  # Will be overridden at runtime
            "seq_len": self.config.max_seq_len,
            "vocab_size": self.config.vocab_size,
            "num_puzzle_identifiers": num_puzzle_identifiers,
            "puzzle_emb_ndim": self.config.puzzle_emb_ndim,
            
            "hidden_size": self.config.hidden_size,
            "num_heads": self.config.num_heads,
            "H_layers": self.config.H_layers,
            "L_layers": self.config.L_layers,
            "H_cycles": self.config.H_cycles,
            "L_cycles": self.config.L_cycles,
            "expansion": self.config.expansion,
            
            "halt_max_steps": self.config.halt_max_steps,
            "halt_exploration_prob": self.config.halt_exploration_prob,
            
            "pos_encodings": self.config.pos_encodings,
            "rope_theta": self.config.rope_theta,
            "forward_dtype": self.config.forward_dtype,
            
            "causal": False
        }
        
        with torch.device(self.device):
            self.model = HierarchicalReasoningModel_ACTV1(model_config)
            
            if self.compile_model and "DISABLE_COMPILE" not in os.environ:
                self.model = torch.compile(self.model, dynamic=False)
        
        self._initialized = True
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model weights from checkpoint."""
        if not self._initialized:
            raise RuntimeError("Model not initialized. Call initialize() first.")
        
        state_dict = torch.load(checkpoint_path, map_location=self.device)
        
        # Handle torch.compile prefix
        try:
            self.model.load_state_dict(state_dict, assign=True)
        except:
            cleaned_state_dict = {
                k.removeprefix("_orig_mod."): v 
                for k, v in state_dict.items()
            }
            self.model.load_state_dict(cleaned_state_dict, assign=True)
    
    def encode_input(
        self,
        data: bytes | str | List[int],
        puzzle_id: int = 0
    ) -> Dict[str, torch.Tensor]:
        """
        Encode input data for the model.
        
        Args:
            data: Raw input (bytes, string, or token IDs)
            puzzle_id: Identifier for the specific analysis task
            
        Returns:
            Dictionary with model inputs
        """
        # Convert to token IDs
        if isinstance(data, str):
            tokens = list(data.encode('utf-8'))
        elif isinstance(data, bytes):
            tokens = list(data)
        else:
            tokens = data
        
        # Pad/truncate to max_seq_len
        if len(tokens) < self.config.max_seq_len:
            tokens = tokens + [0] * (self.config.max_seq_len - len(tokens))
        else:
            tokens = tokens[:self.config.max_seq_len]
        
        return {
            "inputs": torch.tensor([tokens], dtype=torch.long, device=self.device),
            "puzzle_identifiers": torch.tensor([puzzle_id], dtype=torch.long, device=self.device),
            "labels": torch.zeros((1, self.config.max_seq_len), dtype=torch.long, device=self.device)
        }
    
    @torch.inference_mode()
    def analyze(
        self,
        input_data: bytes | str | List[int] | Dict[str, torch.Tensor],
        task_type: SecurityTaskType = SecurityTaskType.VULN_DETECTION,
        puzzle_id: int = 0,
        return_raw_logits: bool = False
    ) -> SecurityAnalysisResult:
        """
        Perform security analysis on input data.
        
        Args:
            input_data: Raw input or pre-encoded batch
            task_type: Type of security analysis task
            puzzle_id: Task identifier for learned embeddings
            return_raw_logits: Whether to include raw model outputs
            
        Returns:
            SecurityAnalysisResult with predictions and metadata
        """
        if not self._initialized:
            raise RuntimeError("Model not initialized. Call initialize() first.")
        
        self.model.eval()
        
        # Encode if needed
        if isinstance(input_data, dict):
            batch = {k: v.to(self.device) for k, v in input_data.items()}
        else:
            batch = self.encode_input(input_data, puzzle_id)
        
        # Initialize carry
        carry = self.model.initial_carry(batch)
        
        # Run reasoning loop
        reasoning_steps = 0
        final_logits = None
        
        while True:
            carry, outputs = self.model(carry=carry, batch=batch)
            reasoning_steps += 1
            final_logits = outputs["logits"]
            
            # Check if all samples halted
            if carry.halted.all():
                break
        
        # Get predictions
        predictions = final_logits.argmax(dim=-1)
        confidence_scores = F.softmax(final_logits, dim=-1).max(dim=-1).values
        
        # Build result
        result = SecurityAnalysisResult(
            task_type=task_type,
            predictions=predictions,
            confidence_scores=confidence_scores,
            reasoning_steps=reasoning_steps,
            halt_decision=True,
            raw_logits=final_logits if return_raw_logits else None
        )
        
        # Post-process based on task type
        result = self._postprocess_result(result, task_type, batch)
        
        return result
    
    def _postprocess_result(
        self,
        result: SecurityAnalysisResult,
        task_type: SecurityTaskType,
        batch: Dict[str, torch.Tensor]
    ) -> SecurityAnalysisResult:
        """Apply task-specific post-processing."""
        
        if task_type == SecurityTaskType.VULN_DETECTION:
            # Extract potential vulnerability locations
            vulns = self._extract_vulnerabilities(result, batch)
            result.vulnerabilities = vulns
            
        elif task_type == SecurityTaskType.ATTACK_PATH:
            # Extract attack path from predictions
            path = self._extract_attack_path(result, batch)
            result.attack_path = path
        
        return result
    
    def _extract_vulnerabilities(
        self,
        result: SecurityAnalysisResult,
        batch: Dict[str, torch.Tensor]
    ) -> List[Dict[str, Any]]:
        """Extract vulnerability information from model predictions."""
        vulnerabilities = []
        
        predictions = result.predictions[0].cpu().numpy()
        confidence = result.confidence_scores[0].cpu().numpy()
        
        # Simple thresholding for demo - in practice use trained classifier head
        for idx, (pred, conf) in enumerate(zip(predictions, confidence)):
            if pred > 0 and conf > 0.8:  # Non-zero prediction with high confidence
                vulnerabilities.append({
                    "position": idx,
                    "type_id": int(pred),
                    "confidence": float(conf),
                    "severity": "high" if conf > 0.95 else "medium" if conf > 0.85 else "low"
                })
        
        return vulnerabilities
    
    def _extract_attack_path(
        self,
        result: SecurityAnalysisResult,
        batch: Dict[str, torch.Tensor]
    ) -> List[str]:
        """Extract attack path from predictions."""
        predictions = result.predictions[0].cpu().numpy()
        
        # Convert prediction sequence to path
        path = []
        for pred in predictions:
            if pred > 0:  # Non-padding token
                path.append(f"step_{pred}")
        
        return path
    
    def batch_analyze(
        self,
        inputs: List[bytes | str],
        task_type: SecurityTaskType = SecurityTaskType.VULN_DETECTION
    ) -> List[SecurityAnalysisResult]:
        """Analyze multiple inputs in a batch."""
        results = []
        for i, inp in enumerate(inputs):
            result = self.analyze(inp, task_type, puzzle_id=i)
            results.append(result)
        return results


def create_security_reasoner(
    checkpoint_path: Optional[str] = None,
    config: Optional[SecurityReasonerConfig] = None,
    **kwargs
) -> SecurityReasoner:
    """
    Factory function to create a SecurityReasoner instance.
    
    Args:
        checkpoint_path: Path to pretrained model checkpoint
        config: Configuration (uses defaults if None)
        **kwargs: Additional config overrides
        
    Returns:
        Initialized SecurityReasoner
    """
    if config is None:
        config = SecurityReasonerConfig(**kwargs)
    
    reasoner = SecurityReasoner(config)
    reasoner.initialize()
    
    if checkpoint_path:
        reasoner.load_checkpoint(checkpoint_path)
    
    return reasoner
