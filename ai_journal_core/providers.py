"""LLMプロバイダ抽象化。今はOpenRouter無料エンドポイント、将来差し替え可能。

契約: call(prompt, stage) -> (parsed_json|None, raw_text)
      usage_log に全呼び出しを記録する。
      費用が発生したら PaidApiStop を投げて即停止する（全プロバイダ共通）。
"""
import json
import os
import re
import time
import urllib.error
import urllib.request


class PaidApiStop(RuntimeError):
    """有料化・課金エラーを検知したら即停止するための例外。"""


class ApiUnavailable(RuntimeError):
    pass


def extract_json(text):
    if not text:
        return None
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", t, re.DOTALL)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except Exception:
        m2 = re.search(r"\{.*\}", t, re.DOTALL)
        if m2:
            try:
                return json.loads(m2.group(0))
            except Exception:
                return None
    return None


class MockProvider:
    """APIキーなしで入出力整形を確認するための固定応答。実評価ではない。"""
    name = "mock"

    def __init__(self, model="mock"):
        self.model = model
        self.mock = True
        self.usage_log = []

    def call(self, prompt, stage, max_tokens=8192, attempts=1):
        self.usage_log.append({"stage": stage, "attempt": 1,
                               "http_status": None, "prompt_tokens": 0,
                               "completion_tokens": 0, "cost": 0,
                               "empty": False, "mock": True})
        if stage == "truth_check":
            return {"verdict": "pass",
                    "checks": {"fabrication": "none_detected",
                               "logical_leap": "none_detected",
                               "plagiarism": "none_detected"},
                    "confidence": 0.9, "reasons": ["[mock] 固定応答"],
                    "citations": []}, ""
        if stage == "citation_prediction":
            return {"predicted_citations_15y": 6.4, "low_estimate": 1.2,
                    "high_estimate": 25.0,
                    "rationale": "[mock] 固定応答。実評価ではない。"}, ""
        if stage == "internal_scoring":
            return {"total_score": 70, "novelty_score": 72,
                    "bottleneck_score": 68, "root_relevance_score": None,
                    "synergy_score": None, "field_usefulness_score": None,
                    "social_impact_score": None, "beneficiary_score": None,
                    "isolation_novelty_score": None,
                    "element_tags": ["field:math"],
                    "rationale": "[mock] 固定応答"}, ""
        if stage == "tagging":
            return {"element_tags": ["field:math"],
                    "tag_evidence": [{"tag": "field:math", "evidence": None}],
                    "tag_roles": {}, "tag_role_evidence": {},
                    "omitted_concepts": []}, ""
        if stage == "similar_confirm":
            return {"sure": [1], "possible": [2, 3]}, ""
        if stage == "press_release":
            return {"verdict": "pass", "groundbreaking_score": 70,
                    "closeness_to_realization_score": 55,
                    "reasons": ["[mock] 固定応答"],
                    "exaggeration_notes": []}, ""
        return {}, ""


class OpenRouterProvider:
    name = "openrouter"

    def __init__(self, config, api_key=None):
        self.config = config
        self.model = config.get("model", "meta/muse-ember-1.1:free")
        self.api_key = api_key or os.environ.get(
            "OPENROUTER_API_KEY", "").strip()
        self.base = os.environ.get("OPENROUTER_BASE_URL",
                                   "https://openrouter.ai/api/v1")
        self.mock = False
        self.usage_log = []

    def call(self, prompt, stage, max_tokens=8192, attempts=4):
        if not self.api_key:
            raise ApiUnavailable(
                "OPENROUTER_API_KEY が未設定です。環境変数に設定するか、"
                "モックモード（--mock）を使ってください。")
        mt = max_tokens
        for attempt in range(1, attempts + 1):
            status, result = self._post(prompt, mt)
            usage = (result or {}).get("usage") or {}
            cost = usage.get("cost")
            text = ""
            if status == 200:
                try:
                    text = result["choices"][0]["message"]["content"] or ""
                except Exception:
                    text = ""
            self.usage_log.append({
                "stage": stage, "attempt": attempt, "http_status": status,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "cost": cost, "empty": not text.strip()})
            if status == 402 or (cost is not None and float(cost) > 0):
                raise PaidApiStop(
                    "API費用が発生しました (http=%s cost=%s)。処理を停止します。"
                    % (status, cost))
            raw = json.dumps(result, ensure_ascii=False).lower() if result else ""
            if status != 200 and "billing" in raw:
                raise PaidApiStop("billingエラーを検知しました。処理を停止します。")
            if status == 429:
                time.sleep(min(60, 10 * attempt))
                continue
            parsed = extract_json(text)
            if parsed is not None:
                return parsed, text
            mt = 8192 if mt <= 4096 else 16384
            time.sleep(2 * attempt)
        return None, ""

    def _post(self, prompt, max_tokens):
        payload = {"model": self.model,
                   "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens,
                   "reasoning": {"effort": self.config.get(
                       "reasoning_effort", "low")}}
        req = urllib.request.Request(
            self.base + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"), method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("Authorization", "Bearer " + self.api_key)
        req.add_header("X-Title", "AI journal evaluation")
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            try:
                return e.code, json.loads(body)
            except Exception:
                return e.code, {"error": body}
        except Exception as e:
            return None, {"error": str(e)}


def make_provider(config, mock=False):
    if mock or config.get("provider") == "mock":
        return MockProvider()
    if config.get("provider") == "openrouter":
        return OpenRouterProvider(config)
    raise ApiUnavailable("未知のプロバイダ: %s" % config.get("provider"))
