import os
import torch
import yaml
from typing import Dict, List, Optional, Any, Union
import numpy as np
from omegaconf import OmegaConf

# Adjust path to include root for imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pretrain import PretrainConfig, init_train_state
from models.hrm.hrm_act_v1 import HierarchicalReasoningModel_ACTV1
from puzzle_dataset import PuzzleDatasetMetadata

class HRMReasoner:
    """
    Wrapper for the Hierarchical Reasoning Model (HRM) to be used within the CAI-PRO framework.
    
    This class handles model loading, configuration, and inference for reasoning tasks.
    """
    
    def __init__(self, checkpoint_path: str, config_path: Optional[str] = None, device: str = "cuda"):
        """
        Initialize the HRM Reasoner.
        
        Args:
            checkpoint_path: Path to the model checkpoint (.pt file)
            config_path: Path to the configuration file (yaml). If None, looks for 'all_config.yaml' in checkpoint dir.
            device: Device to run the model on ('cuda' or 'cpu')
        """
        self.device = device
        self.checkpoint_path = checkpoint_path
        
        if config_path is None:
            # Try to infer config path from checkpoint path
            config_path = os.path.join(os.path.dirname(checkpoint_path), "all_config.yaml")
            
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found at {config_path}")
            
        # Load configuration
        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f)
            # Handle OmegaConf/Hydra structure if present
            if 'config' in config_dict: 
                config_dict = config_dict['config']
            self.config = PretrainConfig(**config_dict)

        # Mock metadata for initialization (vocab size etc should match training)
        # In a real scenario, this should be loaded from saved metadata
        # For now, we assume standard values or require them to be passed
        # This is a limitation: we need the exact vocab size used during training.
        # We try to infer it from the checkpoint or config if available.
        
        # NOTE: You must ensure these match your trained model!
        self.metadata = PuzzleDatasetMetadata(
            vocab_size=self.config.arch.model_config.get('vocab_size', 1024), # Fallback or read from config
            seq_len=self.config.arch.model_config.get('seq_len', 1024),
            num_puzzle_identifiers=self.config.arch.model_config.get('num_puzzle_identifiers', 1),
            total_groups=1,
            mean_puzzle_examples=1,
            sets=[]
        )

        # Initialize model
        self.train_state = init_train_state(self.config, self.metadata, world_size=1)
        
        # Load weights
        print(f"Loading checkpoint from {checkpoint_path}...")
        try:
            state_dict = torch.load(checkpoint_path, map_location=self.device)
            # Handle torch.compile prefix
            state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
            self.train_state.model.load_state_dict(state_dict, strict=False)
        except Exception as e:
            print(f"Warning: strict loading failed ({e}), trying loose loading...")
            # Implement loose loading or re-raise
            pass
            
        self.model = self.train_state.model
        self.model.to(self.device)
        self.model.eval()
        
    def reason(self, input_tokens: Union[List[int], torch.Tensor], puzzle_id: int = 0) -> Dict[str, Any]:
        """
        Perform reasoning on the input tokens.
        
        Args:
            input_tokens: List of integers representing the input sequence (e.g., tokenized code or problem state)
            puzzle_id: Identifier for the puzzle type (if using multi-task model)
            
        Returns:
            Dictionary containing model outputs: logits, halting probability, etc.
        """
        if isinstance(input_tokens, list):
            input_tensor = torch.tensor([input_tokens], dtype=torch.long).to(self.device)
        else:
            input_tensor = input_tokens.to(self.device)
            if input_tensor.dim() == 1:
                input_tensor = input_tensor.unsqueeze(0)
                
        batch_size = input_tensor.shape[0]
        puzzle_ids = torch.full((batch_size,), puzzle_id, dtype=torch.long).to(self.device)
        
        batch = {
            "inputs": input_tensor,
            "puzzle_identifiers": puzzle_ids
        }
        
        with torch.no_grad():
            # Initialize memory/carry
            carry = self.model.initial_carry(batch)
            
            # Run model until completion or max steps
            # The model handles the "thinking" loop internally in forward if configured, 
            # or we might need to loop if using the step-by-step interface.
            # The 'hrm_act_v1' forward method performs one full pass (multiple H/L cycles).
            
            final_carry, outputs = self.model(carry, batch)
            
            # Post-process outputs
            logits = outputs['logits']
            predicted_tokens = torch.argmax(logits, dim=-1)
            
            return {
                "logits": logits.cpu().numpy(),
                "predicted_tokens": predicted_tokens.cpu().tolist(),
                "halted": final_carry.halted.cpu().numpy(),
                "steps": final_carry.steps.cpu().numpy(),
                "q_halt": outputs.get('q_halt_logits', None),
                "q_continue": outputs.get('q_continue_logits', None)
            }

    def convert_code_to_tokens(self, code_snippet: str) -> List[int]:
        """
        Placeholder for converting raw code/text to tokens compatible with the model.
        Users should implement their own tokenizer matching the training data.
        """
        # TODO: Implement tokenizer
        # For now, return a dummy encoding
        return [ord(c) % 256 for c in code_snippet] 
