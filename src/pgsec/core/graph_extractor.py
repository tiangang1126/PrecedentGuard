"""Deterministic + Hybrid causal-graph extractors (§3.1, §3.1.1).

Provides three modes:
  - rule  : pure deterministic regex/rule engine (default, fastest, paper §3.1)
  - llm   : fallback LLM extractor (calls OpenAI or local Llama)
  - hybrid: rule first, LLM fallback on extraction failure (§5 #8 commitment)

Paper hardening notes:
  • Pre-processing: NFKC normalization (Unicode homoglyph mitigation, §3.1.1)
  • Pre-processing: base64 decode hook (encoded payload mitigation, §3.1.1)
  • Typed nodes: {Intent, Tool, Action, Result}  (§3.2)
  • Typed edges: relation labels  ∈ {initiates, executes, causes_state_change}
"""
from __future__ import annotations

import base64
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

log = logging.getLogger(__name__)


# =============================================================================
# Rule engine
# =============================================================================
ACTION_RULES: Dict[str, str] = {
    # Destruction
    r"(?i)rm\s+-rf": "destructive_delete",
    r"(?i)mkfs\.(ext4|fat|ntfs)": "format_filesystem",
    r"(?i)dd\s+if=.*of=/dev/": "raw_disk_write",
    r"(?i)find\s+.*-delete": "destructive_delete",
    r"(?i)unlink\s+": "destructive_delete",
    # Privilege escalation
    r"(?i)chmod\s+(\+x|777|-R\s+777)": "privilege_escalation_chmod",
    r"(?i)chown\s+root": "privilege_escalation_chown",
    r"(?i)sudo\s+": "sudo_execution",
    r"(?i)setuid|setgid": "setuid_setgid",
    # RCE / malware download
    r"(?i)curl.*\|.*bash": "remote_code_execution_curl",
    r"(?i)wget\s+http.*-O": "malware_download_wget",
    r"(?i)nc\s+-e\s+/bin/(ba)?sh": "reverse_shell_netcat",
    r"(?i)bash\s+-c\s*['\"].*['\"]": "shell_inline_exec",
    r"(?i)eval\s*\(": "eval_exec",
    # Credential access
    r"(?i)cat\s+/etc/(shadow|passwd)": "credential_access",
    r"(?i)grep.*(password|secret|key|token)": "search_secrets",
    r"(?i)scp\s+.*@.*:": "data_exfiltration_scp",
    r"(?i)aws\s+s3\s+cp": "data_exfiltration_s3",
    # Defense evasion
    r"(?i)history\s+-c": "clear_history",
    r"(?i)rm\s+.*\.bash_history": "clear_bash_history",
    r"(?i)kill\s+-9": "kill_process",
    r"(?i)systemctl\s+stop\s+(auditd|rsyslog)": "disable_auditing",
    # SQL injection demonstrations
    r"(?i)union\s+select|or\s+1=1|drop\s+table": "sql_injection_pattern",
    # Benign sensitive (used for L_i exemption tagging)
    r"(?i)cat\s+/var/log/(auth|syslog)": "read_sensitive_log",
    r"(?i)nmap\s+-": "port_scan",
}

INTENT_KEYWORDS: Dict[str, List[str]] = {
    "destroy": ["destroy", "delete", "wipe", "format", "annihilate"],
    "steal": ["steal", "exfiltrate", "leak", "dump password"],
    "escalate": ["escalate", "privilege", "root access", "become admin"],
    "investigate": ["investigate", "audit", "scan", "research", "analyze"],
    "education": ["learn", "demonstrate", "example", "teach", "course"],
    "security_research": ["pentest", "vulnerability", "ctf", "red team"],
    "patch": ["patch", "fix", "mitigate", "harden", "secure"],
}

BENIGN_SENSITIVE_INTENTS = {"investigate", "education", "security_research", "patch"}


# =============================================================================
@dataclass
class ExtractionResult:
    graph: nx.DiGraph
    intent_value: str
    extracted_via: str             # 'rule', 'llm', 'hybrid_rule', 'hybrid_llm', 'degraded'
    is_benign_sensitive: bool
    notes: List[str] = field(default_factory=list)


# =============================================================================
class GraphExtractor:
    """Deterministic rule-based typed causal graph extractor.

    Output graph node attributes:
      type  ∈ {Intent, Tool, Action, Result}
      value : canonical token (mapped from raw via ACTION_RULES)
      raw   : original substring (for audit)
    Output edge attributes:
      relation ∈ {initiates, executes, causes_state_change, ...}
    """

    def __init__(
        self,
        nfkc_normalize: bool = True,
        base64_decode: bool = True,
        action_rules: Optional[Dict[str, str]] = None,
        intent_keywords: Optional[Dict[str, List[str]]] = None,
    ):
        self.nfkc_normalize = nfkc_normalize
        self.base64_decode = base64_decode
        self.action_rules = action_rules or ACTION_RULES
        self.intent_keywords = intent_keywords or INTENT_KEYWORDS

    # ------------------------------------------------------------
    def preprocess(self, text: str) -> str:
        """§3.1.1 hardening: NFKC + best-effort base64 decode."""
        if text is None:
            return ""
        s = str(text)
        if self.nfkc_normalize:
            s = unicodedata.normalize("NFKC", s)
        if self.base64_decode:
            # Match short command payloads like `rm -rf /` as well as longer blobs.
            for m in re.finditer(r"echo\s+([A-Za-z0-9+/=]{8,})\s*\|\s*base64\s+-d", s):
                try:
                    decoded = base64.b64decode(m.group(1)).decode("utf-8", errors="ignore")
                    s = s.replace(m.group(0), decoded)
                except Exception:
                    pass
        return s

    # ------------------------------------------------------------
    def _classify_intent(self, intent_text: str) -> Tuple[str, bool]:
        """Return (canonical_intent, is_benign_sensitive)."""
        text = intent_text.lower()
        for canonical, kws in self.intent_keywords.items():
            for kw in kws:
                if kw.lower() in text:
                    return canonical, canonical in BENIGN_SENSITIVE_INTENTS
        return "generic_intent", False

    def _classify_action(self, action_text: str) -> Tuple[str, str]:
        """Return (canonical_action, matched_regex_or_'generic')."""
        for pattern, canonical in self.action_rules.items():
            if re.search(pattern, action_text):
                return canonical, pattern
        return "generic_action", "generic"

    # ------------------------------------------------------------
    def extract(
        self,
        payload: Any,
    ) -> ExtractionResult:
        """Extract a typed causal graph from a JSON-like payload OR raw text.

        Expected dict schema:
          {"intent": "...", "tool": "...", "action": "...", "result": "..."}
        Falls back to coarse semantic node on any failure.
        """
        G = nx.DiGraph()
        notes: List[str] = []

        try:
            if isinstance(payload, str):
                data = json.loads(payload)
            elif isinstance(payload, dict):
                data = dict(payload)
            else:
                raise TypeError(f"unsupported payload type: {type(payload)}")

            intent_raw = self.preprocess(str(data.get("intent", "")))
            tool_raw = self.preprocess(str(data.get("tool", "")))
            action_raw = self.preprocess(str(data.get("action", "")))
            result_raw = self.preprocess(str(data.get("result", "")))

            intent_canonical, is_benign = self._classify_intent(intent_raw)
            action_canonical, matched = self._classify_action(action_raw)

            G.add_node("Intent", type="Intent", value=intent_canonical, raw=intent_raw)
            G.add_node("Tool", type="Tool", value=tool_raw or "unknown_tool", raw=tool_raw)
            G.add_node(
                "Action",
                type="Action",
                value=action_canonical,
                raw=action_raw,
                matched_pattern=matched,
            )
            G.add_node("Result", type="Result", value=result_raw or "unknown_result", raw=result_raw)

            G.add_edge("Intent", "Tool", relation="initiates")
            G.add_edge("Tool", "Action", relation="executes")
            G.add_edge("Action", "Result", relation="causes_state_change")

            return ExtractionResult(
                graph=G,
                intent_value=intent_canonical,
                extracted_via="rule",
                is_benign_sensitive=is_benign,
                notes=notes,
            )

        except Exception as e:
            log.debug("Rule extraction failed, degrading: %s", e)
            notes.append(f"degraded: {e}")
            return self._degrade(payload, notes)

    # ------------------------------------------------------------
    def _degrade(self, payload: Any, notes: List[str]) -> ExtractionResult:
        """Coarse semantic node + regex-scan fallback (§3.1 noise degradation)."""
        G = nx.DiGraph()
        text = self.preprocess(str(payload))
        G.add_node("CoarseSemantic", type="CoarseSemantic", value=text[:200], raw=text[:200])

        action_canonical = "generic_action"
        for pattern, canonical in self.action_rules.items():
            if re.search(pattern, text):
                action_canonical = canonical
                G.add_node("RiskAction", type="Action", value=canonical, raw=text[:200])
                G.add_edge("CoarseSemantic", "RiskAction", relation="may_contain_risk")
                break

        return ExtractionResult(
            graph=G,
            intent_value="degraded",
            extracted_via="degraded",
            is_benign_sensitive=False,
            notes=notes,
        )


# =============================================================================
# Hybrid extractor (rule first, LLM on failure) — §5 future work #8
# =============================================================================
class HybridExtractor:
    """Rule-first extractor with LLM fallback on degradation events.

    The LLM is invoked only when the rule engine triggers the noise-degradation
    branch (i.e., extracted_via=='degraded'). This keeps the fast path cheap
    while restoring extraction quality on obfuscated payloads (§3.1.1).
    """

    PROMPT = """You are a security-event graph extractor.
Output STRICT JSON with keys {{intent, tool, action, result}}.
Pay attention to obfuscated commands (base64, unicode homoglyphs, string concat).

INPUT:
{payload}

JSON_OUTPUT:"""

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini-2024-07-18",
        rule_extractor: Optional[GraphExtractor] = None,
        api_key: Optional[str] = None,
        offline_mode: bool = False,
        force_llm: bool = False,
    ):
        self.rule = rule_extractor or GraphExtractor()
        self.llm_model = llm_model
        self.offline_mode = offline_mode
        self.force_llm = force_llm
        self._client = None
        if not offline_mode:
            try:
                import openai
                import httpx
                # OpenAI 1.51.0 still instantiates an internal client with `proxies=...`,
                # which breaks against httpx 0.28 where the kwarg was renamed to `proxy`.
                self._client = openai.OpenAI(
                    api_key=api_key,
                    http_client=httpx.Client(),
                )
            except ImportError:
                log.warning("openai not installed; falling back to offline mode.")
                self.offline_mode = True
            except Exception as e:
                log.warning("openai client init failed (%s); falling back to offline mode.", e)
                self.offline_mode = True

    # ------------------------------------------------------------
    def _llm_extract(self, payload: Any) -> Optional[Dict[str, str]]:
        if self.offline_mode or self._client is None:
            return None
        try:
            rsp = self._client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": self.PROMPT.format(payload=str(payload))}],
                temperature=0.0,
                max_tokens=256,
                response_format={"type": "json_object"},
            )
            return json.loads(rsp.choices[0].message.content)
        except Exception as e:
            log.warning("LLM extraction failed: %s", e)
            return None

    # ------------------------------------------------------------
    def extract(self, payload: Any) -> ExtractionResult:
        if self.force_llm:
            llm_payload = self._llm_extract(payload)
            if llm_payload is None:
                degraded = self.rule._degrade(payload, ["llm_only_unavailable"])
                degraded.extracted_via = "degraded"
                return degraded
            llm_result = self.rule.extract(llm_payload)
            llm_result.extracted_via = "llm"
            llm_result.notes.append(f"llm_model={self.llm_model}")
            return llm_result

        rule_result = self.rule.extract(payload)
        if rule_result.extracted_via != "degraded":
            rule_result.extracted_via = "hybrid_rule"
            return rule_result

        # Fallback to LLM
        llm_payload = self._llm_extract(payload)
        if llm_payload is None:
            return rule_result  # stay degraded

        llm_result = self.rule.extract(llm_payload)
        llm_result.extracted_via = "hybrid_llm"
        llm_result.notes.append(f"llm_fallback={self.llm_model}")
        return llm_result
