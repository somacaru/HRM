"""
Attack Path Analyzer - Network attack path reasoning using HRM.

Leverages HRM's maze-solving capabilities for network attack path analysis:
- Finding optimal paths through network topologies
- Identifying pivot points and lateral movement opportunities
- Multi-stage attack planning
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np
import torch

from .security_reasoner import SecurityReasoner, SecurityReasonerConfig, SecurityTaskType


@dataclass
class NetworkNode:
    """Represents a node in the network topology."""
    id: str
    ip: str
    services: List[Dict[str, Any]]
    vulnerabilities: List[str]
    is_target: bool = False
    is_compromised: bool = False


@dataclass
class AttackPathResult:
    """Result of attack path analysis."""
    path: List[str]
    pivot_points: List[str]
    total_cost: float
    success_probability: float
    required_exploits: List[str]
    reasoning_steps: int


class AttackPathAnalyzer:
    """
    Analyzes network topologies to find optimal attack paths.
    
    Uses HRM's hierarchical reasoning (similar to maze solving):
    - High-level (H): Strategic network segment targeting
    - Low-level (L): Tactical exploitation steps
    
    Example usage:
    ```python
    analyzer = AttackPathAnalyzer()
    
    # Define network topology
    topology = {
        "nodes": [
            NetworkNode(id="dmz_web", ip="10.0.1.1", ...),
            NetworkNode(id="internal_db", ip="10.0.2.1", ...),
        ],
        "edges": [("dmz_web", "internal_db")],
        "start": "external",
        "targets": ["internal_db"]
    }
    
    # Find attack paths
    paths = analyzer.find_attack_paths(topology)
    
    for path in paths:
        print(f"Path: {' -> '.join(path.path)}")
        print(f"Success probability: {path.success_probability:.2%}")
    ```
    """
    
    # Vocabulary for network encoding
    VOCAB = {
        "EMPTY": 0,
        "WALL": 1,
        "PATH": 2,
        "START": 3,
        "TARGET": 4,
        "VULN_HIGH": 5,
        "VULN_MED": 6,
        "VULN_LOW": 7,
        "FIREWALL": 8,
        "IDS": 9,
        "HONEYPOT": 10,
    }
    
    def __init__(
        self,
        reasoner: Optional[SecurityReasoner] = None,
        config: Optional[SecurityReasonerConfig] = None,
        grid_size: int = 32
    ):
        self.grid_size = grid_size
        
        if reasoner is not None:
            self.reasoner = reasoner
        else:
            if config is None:
                config = SecurityReasonerConfig(
                    max_seq_len=grid_size * grid_size,
                    vocab_size=16,  # Network topology tokens
                    hidden_size=384,
                    halt_max_steps=grid_size  # Proportional to network size
                )
            self.reasoner = SecurityReasoner(config)
            self.reasoner.initialize()
    
    def encode_topology(
        self,
        nodes: List[NetworkNode],
        edges: List[Tuple[str, str]],
        start: str,
        targets: List[str]
    ) -> np.ndarray:
        """
        Encode network topology as a grid (similar to maze encoding).
        
        The HRM was trained on maze problems, so we map network topology
        to a grid format that the model can understand.
        """
        # Create adjacency mapping
        node_ids = {node.id: i for i, node in enumerate(nodes)}
        adjacency = {node.id: set() for node in nodes}
        for src, dst in edges:
            adjacency[src].add(dst)
            adjacency[dst].add(src)  # Bidirectional
        
        # Create grid representation
        # We'll use a simplified layout algorithm
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        grid.fill(self.VOCAB["WALL"])  # Default to wall
        
        # Place nodes on grid
        node_positions = self._layout_nodes(nodes, adjacency)
        
        for node in nodes:
            x, y = node_positions[node.id]
            
            # Determine token based on node properties
            if node.id == start:
                token = self.VOCAB["START"]
            elif node.id in targets:
                token = self.VOCAB["TARGET"]
            elif node.vulnerabilities:
                # Use highest severity vulnerability
                if any("critical" in v.lower() for v in node.vulnerabilities):
                    token = self.VOCAB["VULN_HIGH"]
                elif any("high" in v.lower() for v in node.vulnerabilities):
                    token = self.VOCAB["VULN_HIGH"]
                elif any("medium" in v.lower() for v in node.vulnerabilities):
                    token = self.VOCAB["VULN_MED"]
                else:
                    token = self.VOCAB["VULN_LOW"]
            else:
                token = self.VOCAB["PATH"]
            
            grid[y, x] = token
        
        # Draw paths between connected nodes
        for src, dst in edges:
            self._draw_path(grid, node_positions[src], node_positions[dst])
        
        return grid
    
    def _layout_nodes(
        self,
        nodes: List[NetworkNode],
        adjacency: Dict[str, set]
    ) -> Dict[str, Tuple[int, int]]:
        """Simple grid layout for network nodes."""
        positions = {}
        margin = 2
        usable = self.grid_size - 2 * margin
        
        # Simple grid layout
        n = len(nodes)
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        
        for i, node in enumerate(nodes):
            row = i // cols
            col = i % cols
            
            x = margin + int(col * usable / max(1, cols - 1)) if cols > 1 else margin + usable // 2
            y = margin + int(row * usable / max(1, rows - 1)) if rows > 1 else margin + usable // 2
            
            positions[node.id] = (x, y)
        
        return positions
    
    def _draw_path(
        self,
        grid: np.ndarray,
        src: Tuple[int, int],
        dst: Tuple[int, int]
    ) -> None:
        """Draw a path between two points on the grid."""
        x1, y1 = src
        x2, y2 = dst
        
        # Simple L-shaped path
        # Horizontal then vertical
        for x in range(min(x1, x2), max(x1, x2) + 1):
            if grid[y1, x] == self.VOCAB["WALL"]:
                grid[y1, x] = self.VOCAB["PATH"]
        
        for y in range(min(y1, y2), max(y1, y2) + 1):
            if grid[y, x2] == self.VOCAB["WALL"]:
                grid[y, x2] = self.VOCAB["PATH"]
    
    def find_attack_paths(
        self,
        nodes: List[NetworkNode],
        edges: List[Tuple[str, str]],
        start: str,
        targets: List[str],
        max_paths: int = 3
    ) -> List[AttackPathResult]:
        """
        Find optimal attack paths through the network.
        
        Returns multiple paths ranked by success probability.
        """
        # Encode topology
        grid = self.encode_topology(nodes, edges, start, targets)
        
        # Flatten grid for model input
        flat_grid = grid.flatten().tolist()
        
        # Run HRM analysis
        result = self.reasoner.analyze(
            flat_grid,
            task_type=SecurityTaskType.ATTACK_PATH,
            return_raw_logits=True
        )
        
        # Decode paths from predictions
        paths = self._decode_paths(result, grid, nodes, start, targets)
        
        # Sort by success probability
        paths.sort(key=lambda p: p.success_probability, reverse=True)
        
        return paths[:max_paths]
    
    def _decode_paths(
        self,
        result,
        grid: np.ndarray,
        nodes: List[NetworkNode],
        start: str,
        targets: List[str]
    ) -> List[AttackPathResult]:
        """Decode model predictions into attack paths."""
        predictions = result.predictions[0].cpu().numpy()
        
        # Reshape predictions back to grid
        pred_grid = predictions.reshape(self.grid_size, self.grid_size)
        
        # Find path by tracing non-zero predictions
        # This is simplified - real implementation would use proper path extraction
        path_cells = []
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                if pred_grid[y, x] > 0:
                    path_cells.append((x, y, pred_grid[y, x]))
        
        # Sort by prediction value (order along path)
        path_cells.sort(key=lambda c: c[2])
        
        # Map back to node IDs
        node_positions = {node.id: self._get_node_position(nodes, node.id) 
                         for node in nodes}
        pos_to_node = {pos: nid for nid, pos in node_positions.items() 
                       if pos is not None}
        
        path_nodes = []
        for x, y, _ in path_cells:
            if (x, y) in pos_to_node:
                path_nodes.append(pos_to_node[(x, y)])
        
        # Identify pivot points (nodes with multiple connections)
        pivot_points = [
            n for n in path_nodes
            if any(len(node.services) > 1 or len(node.vulnerabilities) > 1 
                   for node in nodes if node.id == n)
        ]
        
        # Calculate success probability based on vulnerabilities along path
        success_prob = self._calculate_success_probability(path_nodes, nodes)
        
        # Identify required exploits
        exploits = []
        for nid in path_nodes:
            for node in nodes:
                if node.id == nid:
                    exploits.extend(node.vulnerabilities)
        
        return [AttackPathResult(
            path=path_nodes if path_nodes else [start] + targets,
            pivot_points=pivot_points,
            total_cost=len(path_nodes),
            success_probability=success_prob,
            required_exploits=exploits,
            reasoning_steps=result.reasoning_steps
        )]
    
    def _get_node_position(
        self,
        nodes: List[NetworkNode],
        node_id: str
    ) -> Optional[Tuple[int, int]]:
        """Get cached position for a node (simplified)."""
        adjacency = {node.id: set() for node in nodes}
        positions = self._layout_nodes(nodes, adjacency)
        return positions.get(node_id)
    
    def _calculate_success_probability(
        self,
        path_nodes: List[str],
        nodes: List[NetworkNode]
    ) -> float:
        """Estimate attack success probability."""
        if not path_nodes:
            return 0.0
        
        # Simple model: each node with vulnerabilities adds to probability
        prob = 1.0
        for nid in path_nodes:
            for node in nodes:
                if node.id == nid:
                    if node.vulnerabilities:
                        # More vulns = higher success
                        node_prob = min(0.95, 0.3 + 0.15 * len(node.vulnerabilities))
                    else:
                        node_prob = 0.1  # Hard to exploit without known vulns
                    prob *= node_prob
        
        return prob
    
    def visualize_path(
        self,
        result: AttackPathResult,
        nodes: List[NetworkNode],
        edges: List[Tuple[str, str]]
    ) -> str:
        """Generate ASCII visualization of attack path."""
        lines = []
        lines.append("=" * 60)
        lines.append("ATTACK PATH ANALYSIS")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"Path: {' -> '.join(result.path)}")
        lines.append(f"Pivot Points: {', '.join(result.pivot_points) if result.pivot_points else 'None'}")
        lines.append(f"Success Probability: {result.success_probability:.1%}")
        lines.append(f"Reasoning Steps: {result.reasoning_steps}")
        lines.append("")
        lines.append("Required Exploits:")
        for exploit in result.required_exploits:
            lines.append(f"  - {exploit}")
        lines.append("=" * 60)
        
        return "\n".join(lines)
