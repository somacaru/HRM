# CAI-PRO Framework Integration for HRM

This directory contains the integration layer for using the Hierarchical Reasoning Model (HRM) within the CAI-PRO framework for tasks such as bug bounties, pentesting automation, and security reasoning.

## Overview

The HRM is a "thinking" model capable of complex, multi-step reasoning without Chain-of-Thought supervision. By integrating this into CAI-PRO, you can leverage its capabilities to:

1.  **Analyze Attack Surfaces**: Decompose complex systems into components and reason about their interactions.
2.  **Generate Exploit Chains**: Plan multi-step attacks (similar to solving a maze or Sudoku) to reach a vulnerability.
3.  **Vulnerability Detection**: Pattern match and reason about code structures to identify subtle bugs.

## Usage

### 1. Installation

Ensure the `cai_pro_integration` folder is in your python path.

### 2. Basic Integration

```python
from cai_pro_integration.wrapper import HRMReasoner

# Load a pre-trained or fine-tuned checkpoint
# NOTE: For security tasks, you MUST fine-tune the model on security datasets first.
reasoner = HRMReasoner(
    checkpoint_path="checkpoints/hrm_security_v1/step_10000.pt",
    device="cuda"
)

# Example: Analyze a code snippet
target_code = """
function login(user) {
    if (user.isAdmin) { ... }
}
"""

# Convert code to tokens (requires your specific tokenizer)
tokens = reasoner.convert_code_to_tokens(target_code)

# Run reasoning
result = reasoner.reason(tokens)

print(f"Prediction: {result['predicted_tokens']}")
print(f"Reasoning Steps: {result['steps']}")
```

## Security Fine-Tuning (CRITICAL)

The default models provided in this repository are trained on **ARC, Sudoku, and Mazes**. While these demonstrate general reasoning capabilities, they **will not work out-of-the-box for security tasks**.

To use this for bug bounties:

1.  **Prepare a Dataset**: Create a dataset of (Vulnerable Code -> Exploit/Fix) or (System State -> Attack Step).
2.  **Format**: Convert your data into the format expected by `PuzzleDataset` (or adapt `puzzle_dataset.py`).
    *   `inputs`: Tokenized code/state.
    *   `labels`: The correct next step or vulnerability classification.
3.  **Train**: Use `pretrain.py` to fine-tune the HRM on your security dataset.

```bash
python pretrain.py data_path=data/my_security_dataset ...
```

## Architecture Benefits for Pentesting

*   **Hidden Reasoning**: HRM performs "thinking" in a latent space (`z_H`, `z_L`). This allows it to simulate attack steps internally before outputting a final exploit.
*   **Data Efficiency**: HRM learns from fewer examples than standard LLMs, which is crucial for high-value, rare vulnerability classes.
*   **OOD Generalization**: HRM generalizes well to out-of-distribution tasks (like unseen vulnerability patterns) better than standard Transformers.
