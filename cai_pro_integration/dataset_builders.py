"""
Dataset Builders for Security-Focused HRM Training.

Provides utilities to build training datasets for:
- Vulnerability pattern detection
- Attack path analysis
- CTF challenge solving
"""

from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import json
import random
import hashlib

import numpy as np

# Try to import pydantic
try:
    from pydantic import BaseModel
except ImportError:
    from dataclasses import dataclass as BaseModel


class VulnPatternDatasetConfig:
    """Configuration for vulnerability pattern dataset."""
    
    def __init__(
        self,
        output_dir: str = "data/vuln-patterns",
        num_examples: int = 10000,
        max_seq_len: int = 1024,
        vocab_size: int = 256,
        num_aug: int = 10,
        seed: int = 42
    ):
        self.output_dir = output_dir
        self.num_examples = num_examples
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.num_aug = num_aug
        self.seed = seed


def build_vuln_pattern_dataset(
    config: Optional[VulnPatternDatasetConfig] = None,
    vulnerability_samples: Optional[List[Dict[str, Any]]] = None
) -> Path:
    """
    Build a vulnerability pattern detection dataset.
    
    This creates training data for the HRM to learn vulnerability patterns.
    The format matches the puzzle dataset format used by HRM.
    
    Args:
        config: Dataset configuration
        vulnerability_samples: List of vulnerability examples with:
            - code: The vulnerable code snippet
            - vuln_type: Type of vulnerability
            - vuln_location: (start, end) position of vulnerability
            
    Returns:
        Path to the created dataset directory
    """
    if config is None:
        config = VulnPatternDatasetConfig()
    
    output_path = Path(config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    random.seed(config.seed)
    np.random.seed(config.seed)
    
    # If no samples provided, generate synthetic examples
    if vulnerability_samples is None:
        vulnerability_samples = _generate_synthetic_vuln_samples(config.num_examples)
    
    # Process samples into HRM format
    train_examples = []
    test_examples = []
    
    for i, sample in enumerate(vulnerability_samples):
        example = _process_vuln_sample(sample, config)
        
        # 90/10 train/test split
        if i % 10 == 0:
            test_examples.append(example)
        else:
            train_examples.append(example)
    
    # Apply augmentations
    augmented_train = []
    for example in train_examples:
        augmented_train.append(example)
        for _ in range(config.num_aug - 1):
            augmented_train.append(_augment_vuln_example(example))
    
    # Save dataset
    _save_puzzle_dataset(output_path, augmented_train, test_examples, config)
    
    print(f"Created vulnerability pattern dataset at {output_path}")
    print(f"  Train examples: {len(augmented_train)}")
    print(f"  Test examples: {len(test_examples)}")
    
    return output_path


def _generate_synthetic_vuln_samples(num_examples: int) -> List[Dict[str, Any]]:
    """Generate synthetic vulnerability code samples."""
    templates = {
        "sql_injection": [
            'query = "SELECT * FROM users WHERE id = " + user_id',
            'cursor.execute("SELECT * FROM users WHERE name = \'%s\'" % name)',
            'db.query(f"DELETE FROM {table} WHERE id = {id}")',
        ],
        "xss": [
            'document.innerHTML = user_input',
            'element.html("<div>" + data + "</div>")',
            'render_template_string(user_template)',
        ],
        "command_injection": [
            'os.system("ping " + host)',
            'subprocess.call(command, shell=True)',
            'eval(user_code)',
        ],
        "path_traversal": [
            'open(base_path + "/" + filename)',
            'os.path.join(upload_dir, user_filename)',
            'read_file("./data/" + path)',
        ],
    }
    
    samples = []
    for _ in range(num_examples):
        vuln_type = random.choice(list(templates.keys()))
        code = random.choice(templates[vuln_type])
        
        # Add context around the vulnerable code
        prefix = f"def process_request(request):\n    "
        suffix = "\n    return response"
        full_code = prefix + code + suffix
        
        # Calculate vulnerability location
        vuln_start = len(prefix)
        vuln_end = vuln_start + len(code)
        
        samples.append({
            "code": full_code,
            "vuln_type": vuln_type,
            "vuln_location": (vuln_start, vuln_end)
        })
    
    return samples


def _process_vuln_sample(
    sample: Dict[str, Any],
    config: VulnPatternDatasetConfig
) -> Dict[str, np.ndarray]:
    """Process a vulnerability sample into HRM input format."""
    code = sample["code"]
    vuln_start, vuln_end = sample["vuln_location"]
    
    # Encode as bytes
    code_bytes = code.encode('utf-8')
    
    # Create input array (byte values)
    inputs = np.zeros(config.max_seq_len, dtype=np.int32)
    inputs[:min(len(code_bytes), config.max_seq_len)] = list(code_bytes[:config.max_seq_len])
    
    # Create labels (1 at vulnerability location, 0 elsewhere)
    labels = np.zeros(config.max_seq_len, dtype=np.int32)
    labels[vuln_start:min(vuln_end, config.max_seq_len)] = 1
    
    # Create puzzle identifier from content hash
    puzzle_id = int(hashlib.md5(code_bytes).hexdigest()[:8], 16)
    
    return {
        "inputs": inputs,
        "labels": labels,
        "puzzle_identifier": puzzle_id,
        "metadata": {
            "vuln_type": sample["vuln_type"],
            "vuln_location": sample["vuln_location"]
        }
    }


def _augment_vuln_example(example: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Augment a vulnerability example."""
    augmented = {
        "inputs": example["inputs"].copy(),
        "labels": example["labels"].copy(),
        "puzzle_identifier": example["puzzle_identifier"],
        "metadata": example.get("metadata", {})
    }
    
    # Simple augmentation: add random whitespace noise
    noise_positions = np.random.randint(0, len(augmented["inputs"]), size=5)
    for pos in noise_positions:
        if augmented["inputs"][pos] == 0:  # Only modify padding
            augmented["inputs"][pos] = 32  # Space character
    
    return augmented


def build_attack_path_dataset(
    output_dir: str = "data/attack-paths",
    num_examples: int = 1000,
    grid_size: int = 32,
    seed: int = 42
) -> Path:
    """
    Build an attack path dataset (similar to maze dataset).
    
    Creates network topology grids where the model learns to find
    optimal attack paths from entry point to target.
    
    The format is compatible with the existing maze dataset format.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    random.seed(seed)
    np.random.seed(seed)
    
    train_examples = []
    test_examples = []
    
    for i in range(num_examples):
        # Generate random network topology
        grid = _generate_network_grid(grid_size)
        
        # Find path using simple BFS
        path = _find_path_bfs(grid, grid_size)
        
        # Create example
        inputs = grid.flatten()
        labels = np.zeros_like(inputs)
        
        # Mark path cells in labels
        for x, y in path:
            idx = y * grid_size + x
            labels[idx] = 1
        
        example = {
            "inputs": inputs.astype(np.int32),
            "labels": labels.astype(np.int32),
            "puzzle_identifier": i
        }
        
        if i % 10 == 0:
            test_examples.append(example)
        else:
            train_examples.append(example)
    
    # Save
    _save_puzzle_dataset(output_path, train_examples, test_examples, 
                         type("Config", (), {"vocab_size": 16, "max_seq_len": grid_size * grid_size})())
    
    print(f"Created attack path dataset at {output_path}")
    print(f"  Train examples: {len(train_examples)}")
    print(f"  Test examples: {len(test_examples)}")
    
    return output_path


def _generate_network_grid(size: int) -> np.ndarray:
    """Generate a random network topology grid."""
    WALL, PATH, START, TARGET, VULN = 1, 2, 3, 4, 5
    
    grid = np.ones((size, size), dtype=np.int32) * WALL
    
    # Create random paths (simplified DFS maze generation)
    stack = [(1, 1)]
    grid[1, 1] = PATH
    
    while stack:
        x, y = stack[-1]
        neighbors = []
        
        for dx, dy in [(0, 2), (0, -2), (2, 0), (-2, 0)]:
            nx, ny = x + dx, y + dy
            if 0 < nx < size - 1 and 0 < ny < size - 1 and grid[ny, nx] == WALL:
                neighbors.append((nx, ny, x + dx // 2, y + dy // 2))
        
        if neighbors:
            nx, ny, mx, my = random.choice(neighbors)
            grid[ny, nx] = PATH
            grid[my, mx] = PATH
            stack.append((nx, ny))
        else:
            stack.pop()
    
    # Add start and target
    grid[1, 1] = START
    grid[size - 2, size - 2] = TARGET
    
    # Add some "vulnerable" nodes
    for _ in range(size // 4):
        x, y = random.randint(1, size - 2), random.randint(1, size - 2)
        if grid[y, x] == PATH:
            grid[y, x] = VULN
    
    return grid


def _find_path_bfs(grid: np.ndarray, size: int) -> List[Tuple[int, int]]:
    """Find path from start to target using BFS."""
    from collections import deque
    
    START, TARGET = 3, 4
    PASSABLE = {2, 3, 4, 5}  # PATH, START, TARGET, VULN
    
    # Find start and target
    start = target = None
    for y in range(size):
        for x in range(size):
            if grid[y, x] == START:
                start = (x, y)
            elif grid[y, x] == TARGET:
                target = (x, y)
    
    if not start or not target:
        return []
    
    # BFS
    queue = deque([(start, [start])])
    visited = {start}
    
    while queue:
        (x, y), path = queue.popleft()
        
        if (x, y) == target:
            return path
        
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < size and 0 <= ny < size:
                if (nx, ny) not in visited and grid[ny, nx] in PASSABLE:
                    visited.add((nx, ny))
                    queue.append(((nx, ny), path + [(nx, ny)]))
    
    return []


def build_ctf_dataset(
    output_dir: str = "data/ctf-challenges",
    num_examples: int = 5000,
    seed: int = 42
) -> Path:
    """
    Build a CTF challenge dataset.
    
    Creates encoded/encrypted challenges with solutions for training
    the HRM to solve CTF-style puzzles.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    random.seed(seed)
    np.random.seed(seed)
    
    import base64
    import codecs
    
    train_examples = []
    test_examples = []
    
    # Flag templates
    flag_templates = [
        "CTF{%s}",
        "FLAG{%s}",
        "flag{%s}",
    ]
    
    encodings = [
        ("base64", lambda s: base64.b64encode(s.encode()).decode()),
        ("rot13", lambda s: codecs.encode(s, 'rot_13')),
        ("hex", lambda s: s.encode().hex()),
        ("reverse", lambda s: s[::-1]),
    ]
    
    for i in range(num_examples):
        # Generate random flag content
        flag_content = ''.join(random.choices('abcdefghijklmnopqrstuvwxyz0123456789_', k=random.randint(8, 16)))
        flag = random.choice(flag_templates) % flag_content
        
        # Apply random encoding
        enc_name, enc_fn = random.choice(encodings)
        encoded = enc_fn(flag)
        
        # Create input (encoded) and label (flag)
        max_len = 256
        inputs = np.zeros(max_len, dtype=np.int32)
        labels = np.zeros(max_len, dtype=np.int32)
        
        encoded_bytes = encoded.encode('utf-8')
        flag_bytes = flag.encode('utf-8')
        
        inputs[:min(len(encoded_bytes), max_len)] = list(encoded_bytes[:max_len])
        labels[:min(len(flag_bytes), max_len)] = list(flag_bytes[:max_len])
        
        example = {
            "inputs": inputs,
            "labels": labels,
            "puzzle_identifier": i,
            "metadata": {"encoding": enc_name}
        }
        
        if i % 10 == 0:
            test_examples.append(example)
        else:
            train_examples.append(example)
    
    # Save
    _save_puzzle_dataset(output_path, train_examples, test_examples,
                         type("Config", (), {"vocab_size": 256, "max_seq_len": 256})())
    
    print(f"Created CTF dataset at {output_path}")
    print(f"  Train examples: {len(train_examples)}")
    print(f"  Test examples: {len(test_examples)}")
    
    return output_path


def _save_puzzle_dataset(
    output_path: Path,
    train_examples: List[Dict],
    test_examples: List[Dict],
    config: Any
) -> None:
    """Save dataset in HRM puzzle format."""
    
    # Save train set
    train_dir = output_path / "train"
    train_dir.mkdir(exist_ok=True)
    
    for i, example in enumerate(train_examples):
        np.save(train_dir / f"{i}_inputs.npy", example["inputs"])
        np.save(train_dir / f"{i}_labels.npy", example["labels"])
    
    # Save test set
    test_dir = output_path / "test"
    test_dir.mkdir(exist_ok=True)
    
    for i, example in enumerate(test_examples):
        np.save(test_dir / f"{i}_inputs.npy", example["inputs"])
        np.save(test_dir / f"{i}_labels.npy", example["labels"])
    
    # Save metadata
    metadata = {
        "vocab_size": getattr(config, 'vocab_size', 256),
        "seq_len": getattr(config, 'max_seq_len', 1024),
        "num_train": len(train_examples),
        "num_test": len(test_examples),
        "pad_id": 0,
        "ignore_label_id": -100,
    }
    
    with open(output_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
