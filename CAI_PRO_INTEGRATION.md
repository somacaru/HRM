# CAI-Pro Integration Guide: HRM for Bug Bounty & Penetration Testing

This guide explains how to integrate the Hierarchical Reasoning Model (HRM) into your CAI-Pro framework for security research, bug bounty hunting, and penetration testing workflows.

## Overview

The HRM is a novel reasoning architecture that excels at complex problem-solving through hierarchical processing. Its capabilities translate well to security applications:

| HRM Capability | Security Application |
|----------------|---------------------|
| Maze solving | Attack path analysis, network pivoting |
| Pattern recognition (ARC) | Vulnerability pattern detection |
| Sudoku solving | Constraint-based security puzzles |
| Multi-step reasoning | Exploit chain development |
| Adaptive computation | Deep vs. shallow analysis based on complexity |

## Architecture Mapping

```
                    ┌─────────────────────────────────┐
                    │         CAI-Pro Framework       │
                    │    (Bug Bounty / Pentest)       │
                    └─────────────────┬───────────────┘
                                      │
                    ┌─────────────────▼───────────────┐
                    │    cai_pro_integration/         │
                    │    ├── security_reasoner.py     │
                    │    ├── attack_path_analyzer.py  │
                    │    ├── vuln_pattern_detector.py │
                    │    ├── ctf_solver.py            │
                    │    └── dataset_builders.py      │
                    └─────────────────┬───────────────┘
                                      │
                    ┌─────────────────▼───────────────┐
                    │   HRM (Hierarchical Reasoning)  │
                    │   ├── H-Level: Strategic        │
                    │   │   (High-level planning)     │
                    │   └── L-Level: Tactical         │
                    │       (Detailed execution)      │
                    └─────────────────────────────────┘
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd workspace

# Install dependencies
pip install -r requirements.txt

# Install CUDA and FlashAttention (see README.md for details)
```

### Basic Usage

```python
from cai_pro_integration import (
    SecurityReasoner,
    SecurityReasonerConfig,
    VulnerabilityPatternDetector,
    AttackPathAnalyzer,
    CTFSolver
)

# Initialize the security reasoner
config = SecurityReasonerConfig(
    hidden_size=384,
    halt_max_steps=16,
    max_seq_len=1024
)
reasoner = SecurityReasoner(config)
reasoner.initialize()

# Optional: Load pretrained checkpoint
# reasoner.load_checkpoint("path/to/security_checkpoint")
```

## Use Cases

### 1. Vulnerability Pattern Detection

Detect security vulnerabilities in source code using HRM's pattern recognition:

```python
from cai_pro_integration import VulnerabilityPatternDetector

detector = VulnerabilityPatternDetector()

code = '''
def login(username, password):
    query = "SELECT * FROM users WHERE username='" + username + "'"
    cursor.execute(query)
    return cursor.fetchone()
'''

findings = detector.scan(code, language="python")

for finding in findings:
    print(f"[{finding.severity}] {finding.vuln_type.value}")
    print(f"  Line {finding.line_number}: {finding.code_snippet}")
    print(f"  CWE: {finding.cwe_id}")
    print(f"  Fix: {finding.recommendation}")
```

**Output:**
```
[critical] sql_injection
  Line 3: query = "SELECT * FROM users WHERE username='" + username + "'"
  CWE: CWE-89
  Fix: Use parameterized queries or prepared statements
```

### 2. Attack Path Analysis

Find optimal attack paths through network infrastructure (similar to HRM's maze-solving):

```python
from cai_pro_integration import AttackPathAnalyzer, NetworkNode

analyzer = AttackPathAnalyzer()

# Define network topology
nodes = [
    NetworkNode(id="dmz_web", ip="10.0.1.1", 
                services=[{"port": 80, "name": "nginx"}],
                vulnerabilities=["CVE-2021-44228"]),
    NetworkNode(id="app_server", ip="10.0.2.1",
                services=[{"port": 8080, "name": "tomcat"}],
                vulnerabilities=["CVE-2020-1938"]),
    NetworkNode(id="db_server", ip="10.0.3.1",
                services=[{"port": 3306, "name": "mysql"}],
                vulnerabilities=[], is_target=True),
]

edges = [("dmz_web", "app_server"), ("app_server", "db_server")]

# Find attack paths
paths = analyzer.find_attack_paths(
    nodes=nodes,
    edges=edges,
    start="external",
    targets=["db_server"]
)

for path in paths:
    print(f"Path: {' -> '.join(path.path)}")
    print(f"Success Probability: {path.success_probability:.1%}")
    print(f"Required Exploits: {path.required_exploits}")
```

### 3. CTF Challenge Solving

Solve CTF challenges using HRM's puzzle-solving capabilities:

```python
from cai_pro_integration import CTFSolver, CTFChallengeType

solver = CTFSolver()

# Solve a crypto challenge
result = solver.solve(
    challenge_data="Q1RGe3JvdDEzX2lzX2Z1bn0=",  # Base64 encoded
    challenge_type=CTFChallengeType.CRYPTO
)

if result.solved:
    print(f"Flag: {result.flag}")
    print("Solution steps:")
    for step in result.solution_steps:
        print(f"  - {step}")
```

**Output:**
```
Flag: CTF{rot13_is_fun}
Solution steps:
  - Analyzing input for encoding patterns...
  - Trying base64 decoding...
  - Found flag using base64!
```

### 4. Batch Security Analysis

Analyze multiple targets efficiently:

```python
from cai_pro_integration import SecurityReasoner, SecurityTaskType

reasoner = SecurityReasoner(config)
reasoner.initialize()

# Batch analyze multiple code snippets
targets = [
    b"eval($_GET['cmd'])",
    b"os.system('rm -rf ' + user_input)",
    b"password = 'admin123'",
]

results = reasoner.batch_analyze(targets, SecurityTaskType.VULN_DETECTION)

for i, result in enumerate(results):
    print(f"\nTarget {i+1}:")
    print(f"  Reasoning steps: {result.reasoning_steps}")
    print(f"  Vulnerabilities found: {len(result.vulnerabilities or [])}")
```

## Training Custom Security Models

### Building Security Datasets

The integration includes dataset builders for training HRM on security-specific tasks:

```python
from cai_pro_integration.dataset_builders import (
    build_vuln_pattern_dataset,
    build_attack_path_dataset,
    build_ctf_dataset
)

# Build vulnerability pattern dataset
build_vuln_pattern_dataset(
    output_dir="data/vuln-patterns",
    num_examples=10000,
    num_aug=10
)

# Build attack path dataset (maze-like)
build_attack_path_dataset(
    output_dir="data/attack-paths",
    num_examples=1000,
    grid_size=32
)

# Build CTF challenge dataset
build_ctf_dataset(
    output_dir="data/ctf-challenges",
    num_examples=5000
)
```

### Training

Train HRM on security datasets:

```bash
# Vulnerability pattern detection
python pretrain.py \
    data_path=data/vuln-patterns \
    epochs=10000 \
    lr=1e-4 \
    weight_decay=1.0

# Attack path analysis (uses maze-solving approach)
python pretrain.py \
    data_path=data/attack-paths \
    epochs=20000 \
    arch.halt_max_steps=32

# CTF solving
python pretrain.py \
    data_path=data/ctf-challenges \
    epochs=5000 \
    arch.L_cycles=6 \
    arch.H_cycles=6
```

## Integration with Existing Tools

### Integration with Burp Suite

```python
from cai_pro_integration import VulnerabilityPatternDetector
import json

detector = VulnerabilityPatternDetector()

def analyze_burp_request(request_json):
    """Analyze Burp Suite request/response for vulnerabilities."""
    request = json.loads(request_json)
    
    # Analyze request body
    if 'body' in request:
        findings = detector.scan(request['body'])
        return detector.generate_report(findings, format="json")
    
    return "[]"
```

### Integration with Nmap

```python
from cai_pro_integration import AttackPathAnalyzer, NetworkNode
import xml.etree.ElementTree as ET

def analyze_nmap_scan(nmap_xml_path):
    """Build attack graph from Nmap scan results."""
    tree = ET.parse(nmap_xml_path)
    
    nodes = []
    for host in tree.findall('.//host'):
        ip = host.find('.//address').get('addr')
        services = []
        vulns = []
        
        for port in host.findall('.//port'):
            services.append({
                'port': int(port.get('portid')),
                'name': port.find('.//service').get('name', 'unknown')
            })
        
        nodes.append(NetworkNode(
            id=ip, ip=ip,
            services=services,
            vulnerabilities=vulns
        ))
    
    analyzer = AttackPathAnalyzer()
    # ... continue with path analysis
```

### Integration with OWASP ZAP

```python
from cai_pro_integration import SecurityReasoner
from zapv2 import ZAPv2

def hrm_enhanced_scan(target_url):
    """Enhance ZAP scanning with HRM analysis."""
    zap = ZAPv2()
    
    # Standard ZAP spider/scan
    zap.spider.scan(target_url)
    zap.ascan.scan(target_url)
    
    # Enhance with HRM
    reasoner = SecurityReasoner()
    reasoner.initialize()
    
    for alert in zap.core.alerts():
        # Deep analysis with HRM
        result = reasoner.analyze(
            alert['evidence'].encode(),
            task_type=SecurityTaskType.VULN_DETECTION
        )
        
        if result.confidence_scores.mean() > 0.8:
            print(f"HRM confirms: {alert['name']}")
```

## Advanced Configuration

### Tuning for Different Security Tasks

```python
# Deep analysis (more reasoning steps, slower)
config_deep = SecurityReasonerConfig(
    hidden_size=512,
    halt_max_steps=32,
    H_cycles=8,
    L_cycles=8
)

# Fast scanning (fewer steps, faster)
config_fast = SecurityReasonerConfig(
    hidden_size=256,
    halt_max_steps=4,
    H_cycles=2,
    L_cycles=2
)

# Binary analysis (larger sequence length)
config_binary = SecurityReasonerConfig(
    max_seq_len=4096,
    vocab_size=256,
    halt_max_steps=16
)
```

### GPU Optimization

```python
import os

# Disable torch.compile for debugging
os.environ["DISABLE_COMPILE"] = "1"

# Multi-GPU training
# torchrun --nproc-per-node 8 pretrain.py data_path=data/security-dataset
```

## Performance Considerations

| Configuration | Use Case | Speed | Accuracy |
|--------------|----------|-------|----------|
| halt_max_steps=4 | Quick triage | Fast | Moderate |
| halt_max_steps=16 | Standard analysis | Balanced | Good |
| halt_max_steps=32 | Deep analysis | Slow | Excellent |

## Roadmap

Future integration plans:

1. **Real-time API scanning** - HTTP request/response analysis
2. **Binary analysis** - Disassembly pattern recognition
3. **Network traffic analysis** - PCAP anomaly detection
4. **Threat intelligence** - IOC pattern matching
5. **Automated exploit generation** - Multi-step exploit chains

## Contributing

To contribute security-specific improvements:

1. Add new vulnerability patterns to `vuln_pattern_detector.py`
2. Create specialized dataset builders in `dataset_builders.py`
3. Submit pretrained checkpoints for security tasks

## License

This integration module follows the same Apache 2.0 license as the main HRM project.
