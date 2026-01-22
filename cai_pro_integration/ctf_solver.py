"""
CTF Solver - Challenge solving using HRM reasoning.

Uses HRM's puzzle-solving capabilities (trained on ARC, Sudoku, Mazes) for:
- Cryptographic puzzle solving
- Reversing challenges
- Logic puzzles and encoded messages
- Pattern recognition challenges
"""

from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
from enum import Enum
import base64
import string

import torch
import numpy as np

from .security_reasoner import SecurityReasoner, SecurityReasonerConfig, SecurityTaskType


class CTFChallengeType(Enum):
    """Types of CTF challenges."""
    CRYPTO = "cryptography"
    REVERSING = "reverse_engineering"
    WEB = "web"
    PWN = "binary_exploitation"
    FORENSICS = "forensics"
    MISC = "miscellaneous"
    STEGO = "steganography"


@dataclass
class CTFSolveResult:
    """Result of CTF solving attempt."""
    challenge_type: CTFChallengeType
    solved: bool
    flag: Optional[str]
    confidence: float
    solution_steps: List[str]
    reasoning_iterations: int
    intermediate_results: List[Any]


class CTFSolver:
    """
    CTF challenge solver using HRM reasoning engine.
    
    Leverages HRM's training on abstract reasoning tasks for:
    - Pattern recognition in encoded data
    - Logical deduction for puzzles
    - Multi-step solution planning
    
    Example usage:
    ```python
    solver = CTFSolver()
    
    # Solve a crypto challenge
    result = solver.solve(
        challenge_data="Gur synt vf: PGS{ebg13_vf_sha}",
        challenge_type=CTFChallengeType.CRYPTO
    )
    
    if result.solved:
        print(f"Flag: {result.flag}")
        print("Solution steps:")
        for step in result.solution_steps:
            print(f"  - {step}")
    ```
    """
    
    # Common CTF patterns
    FLAG_PATTERNS = [
        r'CTF\{[^}]+\}',
        r'FLAG\{[^}]+\}',
        r'flag\{[^}]+\}',
        r'picoCTF\{[^}]+\}',
        r'HTB\{[^}]+\}',
    ]
    
    def __init__(
        self,
        reasoner: Optional[SecurityReasoner] = None,
        config: Optional[SecurityReasonerConfig] = None
    ):
        if reasoner is not None:
            self.reasoner = reasoner
        else:
            if config is None:
                config = SecurityReasonerConfig(
                    max_seq_len=512,
                    vocab_size=256,
                    hidden_size=384,
                    halt_max_steps=32,  # More steps for complex puzzles
                    H_cycles=6,
                    L_cycles=6
                )
            self.reasoner = SecurityReasoner(config)
            self.reasoner.initialize()
    
    def solve(
        self,
        challenge_data: Union[str, bytes],
        challenge_type: CTFChallengeType = CTFChallengeType.MISC,
        hints: Optional[List[str]] = None
    ) -> CTFSolveResult:
        """
        Attempt to solve a CTF challenge.
        
        Args:
            challenge_data: The challenge input (encoded data, puzzle, etc.)
            challenge_type: Type of challenge for specialized handling
            hints: Optional hints to guide solving
            
        Returns:
            CTFSolveResult with solution attempt details
        """
        steps = []
        intermediate = []
        
        # Preprocess based on challenge type
        if challenge_type == CTFChallengeType.CRYPTO:
            return self._solve_crypto(challenge_data, hints)
        elif challenge_type == CTFChallengeType.REVERSING:
            return self._solve_reversing(challenge_data, hints)
        else:
            return self._solve_generic(challenge_data, challenge_type, hints)
    
    def _solve_crypto(
        self,
        data: Union[str, bytes],
        hints: Optional[List[str]] = None
    ) -> CTFSolveResult:
        """Solve cryptographic challenges."""
        steps = []
        intermediate = []
        
        if isinstance(data, bytes):
            data = data.decode('utf-8', errors='ignore')
        
        # Step 1: Identify encoding/cipher type
        steps.append("Analyzing input for encoding patterns...")
        encoding_info = self._identify_encoding(data)
        intermediate.append({"encoding_analysis": encoding_info})
        
        # Step 2: Try common transforms
        transforms_to_try = [
            ("base64", self._try_base64),
            ("base32", self._try_base32),
            ("hex", self._try_hex),
            ("rot13", self._try_rot13),
            ("caesar", self._try_caesar),
            ("xor_single", self._try_xor_single_byte),
        ]
        
        for name, transform_fn in transforms_to_try:
            steps.append(f"Trying {name} decoding...")
            result = transform_fn(data)
            if result:
                intermediate.append({name: result})
                
                # Check if result contains flag
                flag = self._extract_flag(result)
                if flag:
                    steps.append(f"Found flag using {name}!")
                    return CTFSolveResult(
                        challenge_type=CTFChallengeType.CRYPTO,
                        solved=True,
                        flag=flag,
                        confidence=0.95,
                        solution_steps=steps,
                        reasoning_iterations=len(transforms_to_try),
                        intermediate_results=intermediate
                    )
        
        # Step 3: Use HRM for pattern recognition
        steps.append("Using HRM for pattern analysis...")
        hrm_result = self.reasoner.analyze(
            data,
            task_type=SecurityTaskType.CTF_PUZZLE,
            return_raw_logits=True
        )
        
        # Decode HRM output
        predictions = hrm_result.predictions[0].cpu().numpy()
        decoded = bytes([p for p in predictions if 0 < p < 128]).decode('utf-8', errors='ignore')
        
        flag = self._extract_flag(decoded)
        if flag:
            steps.append("HRM found pattern leading to flag!")
            return CTFSolveResult(
                challenge_type=CTFChallengeType.CRYPTO,
                solved=True,
                flag=flag,
                confidence=float(hrm_result.confidence_scores.mean()),
                solution_steps=steps,
                reasoning_iterations=hrm_result.reasoning_steps,
                intermediate_results=intermediate
            )
        
        # Not solved
        return CTFSolveResult(
            challenge_type=CTFChallengeType.CRYPTO,
            solved=False,
            flag=None,
            confidence=0.0,
            solution_steps=steps,
            reasoning_iterations=hrm_result.reasoning_steps,
            intermediate_results=intermediate
        )
    
    def _solve_reversing(
        self,
        data: Union[str, bytes],
        hints: Optional[List[str]] = None
    ) -> CTFSolveResult:
        """Solve reverse engineering challenges."""
        steps = []
        intermediate = []
        
        if isinstance(data, str):
            data = data.encode('utf-8')
        
        steps.append("Analyzing binary data...")
        
        # Look for strings
        strings = self._extract_strings(data)
        intermediate.append({"extracted_strings": strings})
        
        for s in strings:
            flag = self._extract_flag(s)
            if flag:
                steps.append("Found flag in strings!")
                return CTFSolveResult(
                    challenge_type=CTFChallengeType.REVERSING,
                    solved=True,
                    flag=flag,
                    confidence=0.9,
                    solution_steps=steps,
                    reasoning_iterations=1,
                    intermediate_results=intermediate
                )
        
        # Use HRM for pattern analysis
        steps.append("Using HRM for binary pattern analysis...")
        hrm_result = self.reasoner.analyze(
            data,
            task_type=SecurityTaskType.CTF_PUZZLE,
            return_raw_logits=True
        )
        
        return CTFSolveResult(
            challenge_type=CTFChallengeType.REVERSING,
            solved=False,
            flag=None,
            confidence=float(hrm_result.confidence_scores.mean()),
            solution_steps=steps,
            reasoning_iterations=hrm_result.reasoning_steps,
            intermediate_results=intermediate
        )
    
    def _solve_generic(
        self,
        data: Union[str, bytes],
        challenge_type: CTFChallengeType,
        hints: Optional[List[str]] = None
    ) -> CTFSolveResult:
        """Generic puzzle solver using HRM."""
        steps = []
        
        if isinstance(data, bytes):
            data = data.decode('utf-8', errors='ignore')
        
        steps.append("Encoding input for HRM analysis...")
        
        # Use HRM for pattern analysis
        hrm_result = self.reasoner.analyze(
            data,
            task_type=SecurityTaskType.CTF_PUZZLE,
            return_raw_logits=True
        )
        
        steps.append(f"HRM completed {hrm_result.reasoning_steps} reasoning iterations")
        
        # Try to extract flag from predictions
        predictions = hrm_result.predictions[0].cpu().numpy()
        decoded = bytes([p for p in predictions if 0 < p < 128]).decode('utf-8', errors='ignore')
        
        flag = self._extract_flag(decoded)
        if flag:
            steps.append("Found potential flag in HRM output!")
        
        return CTFSolveResult(
            challenge_type=challenge_type,
            solved=flag is not None,
            flag=flag,
            confidence=float(hrm_result.confidence_scores.mean()),
            solution_steps=steps,
            reasoning_iterations=hrm_result.reasoning_steps,
            intermediate_results=[{"decoded": decoded}]
        )
    
    def _identify_encoding(self, data: str) -> Dict[str, Any]:
        """Identify likely encoding of data."""
        analysis = {
            "length": len(data),
            "printable_ratio": sum(c in string.printable for c in data) / max(1, len(data)),
            "has_base64_chars": all(c in string.ascii_letters + string.digits + '+/=' for c in data.replace('\n', '')),
            "has_hex_chars": all(c in '0123456789abcdefABCDEF' for c in data.replace(' ', '')),
            "likely_encodings": []
        }
        
        if analysis["has_base64_chars"] and len(data) % 4 == 0:
            analysis["likely_encodings"].append("base64")
        if analysis["has_hex_chars"] and len(data.replace(' ', '')) % 2 == 0:
            analysis["likely_encodings"].append("hex")
        if analysis["printable_ratio"] > 0.9:
            analysis["likely_encodings"].append("substitution_cipher")
        
        return analysis
    
    def _try_base64(self, data: str) -> Optional[str]:
        """Try base64 decoding."""
        try:
            decoded = base64.b64decode(data).decode('utf-8')
            return decoded
        except:
            return None
    
    def _try_base32(self, data: str) -> Optional[str]:
        """Try base32 decoding."""
        try:
            decoded = base64.b32decode(data).decode('utf-8')
            return decoded
        except:
            return None
    
    def _try_hex(self, data: str) -> Optional[str]:
        """Try hex decoding."""
        try:
            data = data.replace(' ', '').replace('\n', '')
            decoded = bytes.fromhex(data).decode('utf-8')
            return decoded
        except:
            return None
    
    def _try_rot13(self, data: str) -> Optional[str]:
        """Try ROT13 decoding."""
        import codecs
        try:
            decoded = codecs.decode(data, 'rot_13')
            return decoded
        except:
            return None
    
    def _try_caesar(self, data: str) -> Optional[str]:
        """Try all Caesar cipher shifts."""
        results = []
        for shift in range(1, 26):
            decoded = ""
            for c in data:
                if c.isalpha():
                    base = ord('A') if c.isupper() else ord('a')
                    decoded += chr((ord(c) - base + shift) % 26 + base)
                else:
                    decoded += c
            if self._looks_like_english(decoded):
                return decoded
        return None
    
    def _try_xor_single_byte(self, data: str) -> Optional[str]:
        """Try single-byte XOR."""
        data_bytes = data.encode('utf-8')
        for key in range(1, 256):
            try:
                decoded = bytes([b ^ key for b in data_bytes]).decode('utf-8')
                if self._looks_like_english(decoded) or self._extract_flag(decoded):
                    return decoded
            except:
                continue
        return None
    
    def _looks_like_english(self, text: str) -> bool:
        """Check if text looks like English."""
        common_words = ['the', 'and', 'is', 'in', 'to', 'flag', 'ctf']
        text_lower = text.lower()
        return any(word in text_lower for word in common_words)
    
    def _extract_flag(self, text: str) -> Optional[str]:
        """Extract flag pattern from text."""
        import re
        for pattern in self.FLAG_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(0)
        return None
    
    def _extract_strings(self, data: bytes, min_length: int = 4) -> List[str]:
        """Extract printable strings from binary data."""
        strings = []
        current = ""
        
        for byte in data:
            if 32 <= byte < 127:
                current += chr(byte)
            else:
                if len(current) >= min_length:
                    strings.append(current)
                current = ""
        
        if len(current) >= min_length:
            strings.append(current)
        
        return strings
    
    def batch_solve(
        self,
        challenges: List[Tuple[Union[str, bytes], CTFChallengeType]],
    ) -> List[CTFSolveResult]:
        """Solve multiple challenges."""
        return [self.solve(data, ctype) for data, ctype in challenges]
