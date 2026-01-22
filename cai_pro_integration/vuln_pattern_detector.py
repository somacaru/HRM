"""
Vulnerability Pattern Detector - Code/config security analysis using HRM.

Uses HRM's pattern recognition capabilities (similar to ARC puzzles) for:
- Identifying common vulnerability patterns in code
- Configuration security analysis
- Detecting misconfigurations and security anti-patterns
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import re

import torch
import numpy as np

from .security_reasoner import SecurityReasoner, SecurityReasonerConfig, SecurityTaskType


class VulnerabilityType(Enum):
    """Common vulnerability types."""
    SQL_INJECTION = "sql_injection"
    XSS = "xss"
    SSRF = "ssrf"
    IDOR = "idor"
    PATH_TRAVERSAL = "path_traversal"
    COMMAND_INJECTION = "command_injection"
    DESERIALIZATION = "deserialization"
    XXE = "xxe"
    OPEN_REDIRECT = "open_redirect"
    BROKEN_AUTH = "broken_auth"
    CRYPTO_WEAKNESS = "crypto_weakness"
    HARDCODED_SECRET = "hardcoded_secret"
    UNKNOWN = "unknown"


@dataclass
class VulnerabilityFinding:
    """A detected vulnerability finding."""
    vuln_type: VulnerabilityType
    severity: str  # critical, high, medium, low, info
    confidence: float
    location: Tuple[int, int]  # (start, end) byte offset
    line_number: Optional[int]
    code_snippet: str
    description: str
    recommendation: str
    cwe_id: Optional[str] = None
    cvss_score: Optional[float] = None


class VulnerabilityPatternDetector:
    """
    Detects vulnerability patterns in source code and configurations.
    
    Combines traditional pattern matching with HRM-based deep reasoning
    for complex vulnerability detection.
    
    Example usage:
    ```python
    detector = VulnerabilityPatternDetector()
    
    with open("vulnerable_app.py", "r") as f:
        code = f.read()
    
    findings = detector.scan(code, language="python")
    
    for finding in findings:
        print(f"[{finding.severity.upper()}] {finding.vuln_type.value}")
        print(f"  Line {finding.line_number}: {finding.code_snippet}")
        print(f"  Recommendation: {finding.recommendation}")
    ```
    """
    
    # Regex patterns for quick detection (pre-filter for HRM)
    QUICK_PATTERNS = {
        VulnerabilityType.SQL_INJECTION: [
            r'execute\s*\(\s*["\'].*%s',
            r'\.format\s*\(.*\).*(?:SELECT|INSERT|UPDATE|DELETE)',
            r'f["\'].*{.*}.*(?:SELECT|INSERT|UPDATE|DELETE)',
            r'\+\s*.*\+.*(?:SELECT|INSERT|UPDATE|DELETE)',
        ],
        VulnerabilityType.XSS: [
            r'innerHTML\s*=',
            r'document\.write\s*\(',
            r'\.html\s*\(\s*[^)]*\+',
            r'dangerouslySetInnerHTML',
        ],
        VulnerabilityType.COMMAND_INJECTION: [
            r'os\.system\s*\(',
            r'subprocess\..*shell\s*=\s*True',
            r'eval\s*\(',
            r'exec\s*\(',
        ],
        VulnerabilityType.PATH_TRAVERSAL: [
            r'\.\./',
            r'open\s*\([^)]*\+',
            r'os\.path\.join.*request',
        ],
        VulnerabilityType.HARDCODED_SECRET: [
            r'(?:password|secret|api_key|token)\s*=\s*["\'][^"\']+["\']',
            r'(?:AWS|AZURE|GCP).*(?:KEY|SECRET)',
        ],
    }
    
    # Severity mappings
    SEVERITY_MAP = {
        VulnerabilityType.SQL_INJECTION: "critical",
        VulnerabilityType.XSS: "high",
        VulnerabilityType.COMMAND_INJECTION: "critical",
        VulnerabilityType.PATH_TRAVERSAL: "high",
        VulnerabilityType.DESERIALIZATION: "critical",
        VulnerabilityType.XXE: "high",
        VulnerabilityType.SSRF: "high",
        VulnerabilityType.IDOR: "high",
        VulnerabilityType.OPEN_REDIRECT: "medium",
        VulnerabilityType.BROKEN_AUTH: "high",
        VulnerabilityType.CRYPTO_WEAKNESS: "medium",
        VulnerabilityType.HARDCODED_SECRET: "high",
    }
    
    # CWE mappings
    CWE_MAP = {
        VulnerabilityType.SQL_INJECTION: "CWE-89",
        VulnerabilityType.XSS: "CWE-79",
        VulnerabilityType.COMMAND_INJECTION: "CWE-78",
        VulnerabilityType.PATH_TRAVERSAL: "CWE-22",
        VulnerabilityType.DESERIALIZATION: "CWE-502",
        VulnerabilityType.XXE: "CWE-611",
        VulnerabilityType.SSRF: "CWE-918",
        VulnerabilityType.IDOR: "CWE-639",
        VulnerabilityType.OPEN_REDIRECT: "CWE-601",
        VulnerabilityType.BROKEN_AUTH: "CWE-287",
        VulnerabilityType.CRYPTO_WEAKNESS: "CWE-327",
        VulnerabilityType.HARDCODED_SECRET: "CWE-798",
    }
    
    def __init__(
        self,
        reasoner: Optional[SecurityReasoner] = None,
        config: Optional[SecurityReasonerConfig] = None,
        use_hrm_validation: bool = True
    ):
        self.use_hrm_validation = use_hrm_validation
        
        if reasoner is not None:
            self.reasoner = reasoner
        elif use_hrm_validation:
            if config is None:
                config = SecurityReasonerConfig(
                    max_seq_len=2048,  # Larger for code analysis
                    vocab_size=256,
                    hidden_size=512,
                    halt_max_steps=8
                )
            self.reasoner = SecurityReasoner(config)
            self.reasoner.initialize()
        else:
            self.reasoner = None
    
    def scan(
        self,
        code: str,
        language: str = "python",
        filename: Optional[str] = None
    ) -> List[VulnerabilityFinding]:
        """
        Scan code for vulnerability patterns.
        
        Args:
            code: Source code to analyze
            language: Programming language
            filename: Optional filename for context
            
        Returns:
            List of vulnerability findings
        """
        findings = []
        
        # Phase 1: Quick regex-based detection
        quick_findings = self._quick_scan(code)
        
        # Phase 2: HRM-based deep analysis for validation and additional detection
        if self.use_hrm_validation and self.reasoner is not None:
            # Validate quick findings
            validated_findings = self._validate_with_hrm(code, quick_findings)
            
            # Look for additional patterns HRM might catch
            hrm_findings = self._hrm_deep_scan(code)
            
            findings = validated_findings + hrm_findings
        else:
            findings = quick_findings
        
        # Deduplicate
        findings = self._deduplicate_findings(findings)
        
        # Sort by severity
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
        findings.sort(key=lambda f: severity_order.get(f.severity, 5))
        
        return findings
    
    def _quick_scan(self, code: str) -> List[VulnerabilityFinding]:
        """Fast regex-based vulnerability detection."""
        findings = []
        lines = code.split('\n')
        
        for vuln_type, patterns in self.QUICK_PATTERNS.items():
            for pattern in patterns:
                for match in re.finditer(pattern, code, re.IGNORECASE | re.MULTILINE):
                    start, end = match.span()
                    
                    # Find line number
                    line_num = code[:start].count('\n') + 1
                    
                    # Get code snippet
                    snippet_start = max(0, start - 20)
                    snippet_end = min(len(code), end + 20)
                    snippet = code[snippet_start:snippet_end].strip()
                    
                    finding = VulnerabilityFinding(
                        vuln_type=vuln_type,
                        severity=self.SEVERITY_MAP.get(vuln_type, "medium"),
                        confidence=0.7,  # Regex matches have moderate confidence
                        location=(start, end),
                        line_number=line_num,
                        code_snippet=snippet,
                        description=self._get_description(vuln_type),
                        recommendation=self._get_recommendation(vuln_type),
                        cwe_id=self.CWE_MAP.get(vuln_type)
                    )
                    findings.append(finding)
        
        return findings
    
    def _validate_with_hrm(
        self,
        code: str,
        findings: List[VulnerabilityFinding]
    ) -> List[VulnerabilityFinding]:
        """Validate findings using HRM reasoning."""
        validated = []
        
        for finding in findings:
            # Extract context around the finding
            start = max(0, finding.location[0] - 200)
            end = min(len(code), finding.location[1] + 200)
            context = code[start:end]
            
            # Use HRM to validate
            result = self.reasoner.analyze(
                context.encode('utf-8'),
                task_type=SecurityTaskType.VULN_DETECTION
            )
            
            # Check if HRM confirms the vulnerability
            avg_confidence = result.confidence_scores.mean().item()
            
            if avg_confidence > 0.5:
                # HRM confirms - increase confidence
                finding.confidence = min(0.95, finding.confidence + 0.2)
                validated.append(finding)
            elif avg_confidence > 0.3:
                # HRM uncertain - keep with original confidence
                validated.append(finding)
            # else: HRM rejects - filter out (false positive)
        
        return validated
    
    def _hrm_deep_scan(self, code: str) -> List[VulnerabilityFinding]:
        """Use HRM for deep pattern-based vulnerability detection."""
        findings = []
        
        # Split code into chunks for analysis
        chunk_size = 1024
        chunks = [code[i:i+chunk_size] for i in range(0, len(code), chunk_size)]
        
        for i, chunk in enumerate(chunks):
            offset = i * chunk_size
            
            result = self.reasoner.analyze(
                chunk.encode('utf-8'),
                task_type=SecurityTaskType.VULN_DETECTION,
                return_raw_logits=True
            )
            
            # Check for high-confidence predictions
            if result.vulnerabilities:
                for vuln in result.vulnerabilities:
                    if vuln["confidence"] > 0.85:
                        findings.append(VulnerabilityFinding(
                            vuln_type=VulnerabilityType.UNKNOWN,
                            severity=vuln.get("severity", "medium"),
                            confidence=vuln["confidence"],
                            location=(offset + vuln["position"], offset + vuln["position"] + 1),
                            line_number=code[:offset + vuln["position"]].count('\n') + 1,
                            code_snippet=chunk[max(0, vuln["position"]-20):vuln["position"]+20],
                            description="HRM-detected potential vulnerability pattern",
                            recommendation="Manual review recommended"
                        ))
        
        return findings
    
    def _deduplicate_findings(
        self,
        findings: List[VulnerabilityFinding]
    ) -> List[VulnerabilityFinding]:
        """Remove duplicate findings."""
        seen = set()
        unique = []
        
        for finding in findings:
            key = (finding.location[0], finding.vuln_type)
            if key not in seen:
                seen.add(key)
                unique.append(finding)
        
        return unique
    
    def _get_description(self, vuln_type: VulnerabilityType) -> str:
        """Get vulnerability description."""
        descriptions = {
            VulnerabilityType.SQL_INJECTION: "User input is concatenated into SQL query without proper sanitization",
            VulnerabilityType.XSS: "User-controlled data is rendered in HTML without escaping",
            VulnerabilityType.COMMAND_INJECTION: "User input is passed to system command execution",
            VulnerabilityType.PATH_TRAVERSAL: "File path constructed using user input may allow directory traversal",
            VulnerabilityType.HARDCODED_SECRET: "Sensitive credential or secret is hardcoded in source code",
        }
        return descriptions.get(vuln_type, "Potential security vulnerability detected")
    
    def _get_recommendation(self, vuln_type: VulnerabilityType) -> str:
        """Get remediation recommendation."""
        recommendations = {
            VulnerabilityType.SQL_INJECTION: "Use parameterized queries or prepared statements",
            VulnerabilityType.XSS: "Sanitize and encode all user input before rendering in HTML",
            VulnerabilityType.COMMAND_INJECTION: "Avoid shell commands; use safe APIs with input validation",
            VulnerabilityType.PATH_TRAVERSAL: "Validate and sanitize file paths; use allowlists",
            VulnerabilityType.HARDCODED_SECRET: "Move secrets to environment variables or secret management system",
        }
        return recommendations.get(vuln_type, "Review and remediate the security issue")
    
    def generate_report(
        self,
        findings: List[VulnerabilityFinding],
        format: str = "text"
    ) -> str:
        """Generate a findings report."""
        if format == "text":
            return self._generate_text_report(findings)
        elif format == "json":
            import json
            return json.dumps([{
                "type": f.vuln_type.value,
                "severity": f.severity,
                "confidence": f.confidence,
                "line": f.line_number,
                "snippet": f.code_snippet,
                "description": f.description,
                "recommendation": f.recommendation,
                "cwe": f.cwe_id
            } for f in findings], indent=2)
        else:
            raise ValueError(f"Unknown format: {format}")
    
    def _generate_text_report(
        self,
        findings: List[VulnerabilityFinding]
    ) -> str:
        """Generate text format report."""
        lines = []
        lines.append("=" * 70)
        lines.append("VULNERABILITY SCAN REPORT")
        lines.append("=" * 70)
        lines.append("")
        
        # Summary
        by_severity = {}
        for f in findings:
            by_severity[f.severity] = by_severity.get(f.severity, 0) + 1
        
        lines.append("SUMMARY:")
        for sev in ["critical", "high", "medium", "low", "info"]:
            if sev in by_severity:
                lines.append(f"  {sev.upper()}: {by_severity[sev]}")
        lines.append("")
        
        # Details
        lines.append("FINDINGS:")
        lines.append("-" * 70)
        
        for i, f in enumerate(findings, 1):
            lines.append(f"\n[{i}] {f.severity.upper()} - {f.vuln_type.value}")
            lines.append(f"    CWE: {f.cwe_id or 'N/A'}")
            lines.append(f"    Confidence: {f.confidence:.0%}")
            lines.append(f"    Line: {f.line_number}")
            lines.append(f"    Code: {f.code_snippet[:60]}...")
            lines.append(f"    Description: {f.description}")
            lines.append(f"    Recommendation: {f.recommendation}")
        
        lines.append("")
        lines.append("=" * 70)
        
        return "\n".join(lines)
