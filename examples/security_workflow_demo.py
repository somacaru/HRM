#!/usr/bin/env python3
"""
CAI-Pro Security Workflow Demo

This script demonstrates how to use the HRM-based security integration
for bug bounty and penetration testing workflows.

Usage:
    python examples/security_workflow_demo.py

Note: This is a demonstration. For production use, train the HRM on
security-specific datasets first.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cai_pro_integration import (
    VulnerabilityPatternDetector,
    AttackPathAnalyzer,
    CTFSolver,
    CTFChallengeType,
)
from cai_pro_integration.attack_path_analyzer import NetworkNode


def demo_vulnerability_detection():
    """Demonstrate vulnerability pattern detection."""
    print("\n" + "=" * 60)
    print("DEMO 1: Vulnerability Pattern Detection")
    print("=" * 60)
    
    # Sample vulnerable code snippets
    vulnerable_code = '''
import os
import sqlite3

def search_users(request):
    # SQL Injection vulnerability
    username = request.GET.get('username')
    query = "SELECT * FROM users WHERE username = '" + username + "'"
    cursor.execute(query)
    
    # Command injection vulnerability
    filename = request.GET.get('file')
    os.system('cat /var/log/' + filename)
    
    # Hardcoded credentials
    db_password = "admin123"
    
    return cursor.fetchall()
'''
    
    # Create detector (regex-only mode for demo, no GPU required)
    detector = VulnerabilityPatternDetector(use_hrm_validation=False)
    
    # Scan the code
    print("\nScanning code for vulnerabilities...")
    findings = detector.scan(vulnerable_code, language="python")
    
    # Generate report
    report = detector.generate_report(findings, format="text")
    print(report)
    
    return findings


def demo_attack_path_analysis():
    """Demonstrate attack path analysis through network topology."""
    print("\n" + "=" * 60)
    print("DEMO 2: Attack Path Analysis")
    print("=" * 60)
    
    # Define a sample network topology
    nodes = [
        NetworkNode(
            id="external",
            ip="0.0.0.0",
            services=[],
            vulnerabilities=[],
        ),
        NetworkNode(
            id="dmz_webserver",
            ip="10.0.1.10",
            services=[
                {"port": 80, "name": "nginx"},
                {"port": 443, "name": "nginx-ssl"}
            ],
            vulnerabilities=["CVE-2021-44228 (Log4j RCE)"],
        ),
        NetworkNode(
            id="internal_app",
            ip="10.0.2.20",
            services=[
                {"port": 8080, "name": "tomcat"}
            ],
            vulnerabilities=["CVE-2020-1938 (Ghostcat)"],
        ),
        NetworkNode(
            id="database",
            ip="10.0.3.30",
            services=[
                {"port": 3306, "name": "mysql"}
            ],
            vulnerabilities=["CVE-2012-2122 (MySQL Auth Bypass)"],
            is_target=True,
        ),
    ]
    
    edges = [
        ("external", "dmz_webserver"),
        ("dmz_webserver", "internal_app"),
        ("internal_app", "database"),
    ]
    
    print("\nNetwork Topology:")
    print("-" * 40)
    for node in nodes:
        target = " [TARGET]" if node.is_target else ""
        vulns = f" - Vulns: {len(node.vulnerabilities)}" if node.vulnerabilities else ""
        print(f"  {node.id} ({node.ip}){target}{vulns}")
    
    print("\nConnections:")
    for src, dst in edges:
        print(f"  {src} --> {dst}")
    
    # Note: Full attack path analysis requires GPU for HRM
    # This demo shows the structure
    print("\n[Note: Full HRM-based path analysis requires GPU]")
    print("\nSimulated Attack Path Result:")
    print("-" * 40)
    print("Path: external -> dmz_webserver -> internal_app -> database")
    print("Pivot Points: dmz_webserver, internal_app")
    print("Success Probability: ~45%")
    print("\nRequired Exploits:")
    print("  1. CVE-2021-44228 (Log4j RCE) on dmz_webserver")
    print("  2. CVE-2020-1938 (Ghostcat) on internal_app")
    print("  3. CVE-2012-2122 (MySQL Auth Bypass) on database")


def demo_ctf_solving():
    """Demonstrate CTF challenge solving."""
    print("\n" + "=" * 60)
    print("DEMO 3: CTF Challenge Solving")
    print("=" * 60)
    
    # Sample CTF challenges
    challenges = [
        ("Base64", "Q1RGe2Jhc2U2NF9pc19lYXN5fQ=="),
        ("ROT13", "PGS{ebg13_vf_sha}"),
        ("Hex", "4354467b6865785f69735f636f6f6c7d"),
        ("Reverse", "}esrever_si_galf{FTC"),
    ]
    
    # Note: Full CTF solving with HRM requires GPU
    # This demo shows basic encoding detection
    print("\n[Note: Full HRM-based solving requires GPU]")
    print("\nBasic Encoding Detection:")
    print("-" * 40)
    
    import base64
    import codecs
    
    for name, challenge in challenges:
        print(f"\nChallenge: {name}")
        print(f"  Input: {challenge}")
        
        # Try basic decodings
        try:
            if name == "Base64":
                decoded = base64.b64decode(challenge).decode()
            elif name == "ROT13":
                decoded = codecs.decode(challenge, 'rot_13')
            elif name == "Hex":
                decoded = bytes.fromhex(challenge).decode()
            elif name == "Reverse":
                decoded = challenge[::-1]
            else:
                decoded = "Unknown encoding"
            
            print(f"  Decoded: {decoded}")
        except Exception as e:
            print(f"  Error: {e}")


def demo_dataset_building():
    """Demonstrate security dataset building for training."""
    print("\n" + "=" * 60)
    print("DEMO 4: Security Dataset Building")
    print("=" * 60)
    
    print("\nTo train HRM on security tasks, build datasets:")
    print("-" * 40)
    
    print("""
# Vulnerability pattern detection:
from cai_pro_integration.dataset_builders import build_vuln_pattern_dataset
build_vuln_pattern_dataset(
    output_dir="data/vuln-patterns",
    num_examples=10000
)

# Attack path analysis:
from cai_pro_integration.dataset_builders import build_attack_path_dataset
build_attack_path_dataset(
    output_dir="data/attack-paths",
    num_examples=1000,
    grid_size=32
)

# CTF challenges:
from cai_pro_integration.dataset_builders import build_ctf_dataset
build_ctf_dataset(
    output_dir="data/ctf-challenges",
    num_examples=5000
)
""")
    
    print("Then train with:")
    print("""
python pretrain.py data_path=data/vuln-patterns epochs=10000 lr=1e-4
""")


def demo_integration_workflow():
    """Show a complete bug bounty workflow."""
    print("\n" + "=" * 60)
    print("DEMO 5: Complete Bug Bounty Workflow")
    print("=" * 60)
    
    workflow = """
    ┌─────────────────────────────────────────────────────────────┐
    │                  CAI-Pro Bug Bounty Workflow                │
    └─────────────────────────────────────────────────────────────┘
    
    1. RECONNAISSANCE
       │
       ├── Nmap scan → NetworkNode objects
       ├── Directory enumeration → Target list
       └── Technology fingerprinting
       │
       ▼
    2. ATTACK PATH ANALYSIS (HRM)
       │
       ├── Build network topology graph
       ├── AttackPathAnalyzer.find_attack_paths()
       └── Prioritize targets by success probability
       │
       ▼
    3. VULNERABILITY SCANNING (HRM)
       │
       ├── VulnerabilityPatternDetector.scan()
       ├── Analyze source code (if available)
       └── Check configurations
       │
       ▼
    4. EXPLOITATION PLANNING (HRM)
       │
       ├── Multi-step exploit chain reasoning
       ├── Identify pivot points
       └── Plan lateral movement
       │
       ▼
    5. REPORTING
       │
       ├── Generate findings report
       ├── Include HRM confidence scores
       └── Prioritize by severity
    """
    
    print(workflow)


def main():
    """Run all demos."""
    print("\n" + "=" * 70)
    print("   HRM Security Integration Demo for CAI-Pro Framework")
    print("=" * 70)
    
    print("""
This demo shows how to integrate the Hierarchical Reasoning Model (HRM)
into your CAI-Pro framework for bug bounty and penetration testing.

The HRM provides:
  • Pattern recognition (vulnerability detection)
  • Path finding (attack path analysis)
  • Puzzle solving (CTF challenges)
  • Multi-step reasoning (exploit chains)
""")
    
    # Run demos
    demo_vulnerability_detection()
    demo_attack_path_analysis()
    demo_ctf_solving()
    demo_dataset_building()
    demo_integration_workflow()
    
    print("\n" + "=" * 70)
    print("Demo complete! See CAI_PRO_INTEGRATION.md for full documentation.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
