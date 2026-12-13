#!/usr/bin/env python3
"""AI査読AI論文ジャーナル: 3層評価プログラム（規格化引き渡し版 1.0.0）

第1層 真実チェック / 第2層 価値評価（最終評価+内部軸+タグ）/
第3層 ネットワーク配置（似た論文・シナジー提案・位置指標）。
対象は新規論文・プレプリント・修士論文・自由研究等。プレスリリースは別項目で、
論文等の点数と混ぜない（表示・ランキングは種別ごとに分離可能にすること）。

情報アクセスの方針（2026-12-12 オーナー確定）:
実サービスではAI/プログラムはジャーナルの全情報（投稿者・著者・所属・掲載誌・
識別子・投稿履歴・AI開示等）を取得してよい。著者・掲載誌・被引用数等を伏せる
ブラインド制限は、新規論文の15年後引用数を予測させる学習・答え合わせ
（バックテスト）のための方法論であり、実サービスの情報取得制限ではない。
ただし得点は掲載誌の格や、時間のかかる被引用数に依存させず、内容そのものへ
の評価とする。そのため既定（evaluation_mode="service"）では全情報を取得可能
にしつつ、得点付けプロンプトへ著者・所属・掲載誌・被引用数等のメタデータを
入れない（include_metadata_in_prompts で変更可能。入れても加点禁止を明記）。
学習・答え合わせ用には evaluation_mode="blind_backtest" で厳密に伏せる。
評価に使った入力は input_snapshot として結果に記録し、再現可能にする。
AI使用開示だけは、どのモードでも得点付け入力から除去する（評価に未反映）。

データ契約は schemas/ のJSON Schema、HTTP契約は openapi.yaml。
設定は config.json + 環境変数、プロンプトは prompts/registry.json。
LLMは providers.py、保存は storage.py、決定的処理は network.py に分離。
"""
import json
import math
import os
import re
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor

from .config import load_config
from .network import Corpus, compress_abstract, get_corpus
from .providers import ApiUnavailable, PaidApiStop, make_provider

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT_DIR = os.path.join(PKG_DIR, "prompts")
DATA_DIR = os.path.join(PKG_DIR, "data")
SCHEMA_VERSION = "1.0.0"
__version__ = "1.0.0"

__all__ = ["evaluate_paper", "evaluate_submission", "blind_text",
           "extract_pdf_text", "build_evaluation_input", "Corpus",
           "get_corpus", "PaidApiStop", "ApiUnavailable"]


def load_prompt(name, config):
    registry = json.load(open(os.path.join(PROMPT_DIR, "registry.json"),
                              encoding="utf-8"))
    version = config.get("prompt_versions", {}).get(name)
    filename = registry["prompts"][name][version]
    with open(os.path.join(PROMPT_DIR, filename), encoding="utf-8") as f:
        return f.read()


# --------------------------------------------------------------------------
# PDFテキスト抽出
# --------------------------------------------------------------------------
def extract_pdf_text(path):
    try:
        from pypdf import PdfReader  # type: ignore
        reader = PdfReader(path)
        text = "\n".join((p.extract_text() or "") for p in reader.pages).strip()
        if text:
            return text, "pypdf"
        raise ValueError("PDFからテキストを抽出できませんでした（スキャン画像PDFの可能性）")
    except ImportError:
        pass
    try:
        out = subprocess.run(["pdftotext", "-layout", path, "-"],
                             capture_output=True, text=True, timeout=120)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip(), "pdftotext"
    except Exception:
        pass
    raise RuntimeError(
        "PDF抽出手段がありません。`pip install pypdf` を実行するか、"
        "タイトル+要旨テキストで入力してください。")


# --------------------------------------------------------------------------
# 得点付け入力の整形（実サービス=全情報取得可、ブラインドは学習・答え合わせ用）
# --------------------------------------------------------------------------
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b(?:github\.com|gitlab\.com|huggingface\.co|"
    r"arxiv\.org|doi\.org)/\S*)", re.IGNORECASE)
_ARXIV_RE = re.compile(r"arXiv:\s*\d{4}\.\d{4,5}(v\d+)?", re.IGNORECASE)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/\S+")
_AFFILIATION_WORDS = (
    "university", "universität", "department", "institute", "institut",
    "faculty", "school of", "college", "laboratory", "center for",
    "centre for", "academy", "hospital", "corporation",
    "大学", "学部", "学科", "研究所", "研究科")
_SECTION_HEADS = (
    "acknowledgement", "acknowledgment", "ai use", "use of ai",
    "ai declaration", "declaration of ai", "generative ai",
    "statement on ai", "ai assistance", "ai disclosure", "disclosure of ai",
    "funding", "conflict of interest", "competing interest",
    "data availability", "code availability", "author contribution",
    "references", "bibliography")


_AI_DISCLOSURE_HEADS = (
    "ai use", "use of ai", "ai declaration", "declaration of ai",
    "generative ai", "statement on ai", "ai assistance", "ai disclosure",
    "disclosure of ai")


def blind_text(text, strict=True):
    """得点付け入力の整形。AI開示は除去して記録するだけで評価に使わない。

    strict=True（blind_backtest: 学習・答え合わせ用）:
        著者・所属・メール・URL類・謝辞・AI開示・参考文献等を除去する。
    strict=False（service: 実サービス既定）:
        全情報の取得は制限しない。得点付け入力からはAI開示の節と連絡先
        メールだけを除去する（AI開示を評価に反映させないため）。著者名等が
        本文に残っても、得点付けプロンプト側で肩書き・掲載誌・被引用数に
        よる加点禁止を明記する。メタデータ自体をプロンプトに入れるかは
        config の include_metadata_in_prompts で決める（既定は入れない）。
    """
    removed, warnings, kept = [], [], []
    skip = False
    for ln in text.splitlines():
        stripped, low = ln.strip(), ln.strip().lower()
        is_head = bool(re.match(r"^(#+|\d+(\.\d+)*\.?)\s+\S", stripped)) or \
            low in ("acknowledgements", "acknowledgments", "references")
        if is_head:
            head = re.sub(r"^(#+|\d+(\.\d+)*\.?)\s*", "", low)
            heads = _SECTION_HEADS if strict else _AI_DISCLOSURE_HEADS
            if any(k in head for k in heads):
                skip = True
                removed.append({"kind": "section", "text": stripped[:120]})
                continue
            skip = False
        if skip:
            continue
        patterns = ((_EMAIL_RE, "email", "[email]"),
                    (_URL_RE, "url", "[domain]"),
                    (_ARXIV_RE, "arxiv_id", "[id]"),
                    (_DOI_RE, "doi", "[doi]")) if strict else \
            ((_EMAIL_RE, "email", "[email]"),)
        for regex, kind, repl in patterns:
            if regex.search(ln):
                removed.append({"kind": kind, "text": stripped[:120]})
                ln = regex.sub(repl, ln)
        if strict and any(w in low for w in _AFFILIATION_WORDS) \
                and len(stripped) < 160:
            removed.append({"kind": "affiliation_line", "text": stripped[:120]})
            continue
        kept.append(ln)
    out = "\n".join(kept).strip()
    for regex, label in ((_EMAIL_RE, "メールアドレス"), (_URL_RE, "URL類")):
        if regex.search(out):
            warnings.append(label + "が残存している可能性がある")
    if re.search(r"cited by|被引用|times cited", out, re.IGNORECASE):
        warnings.append("被引用数を示す記述が含まれている可能性がある")
    return out, removed, warnings


SCORE_INDEPENDENCE_INSTRUCTION = (
    "重要: 掲載誌の格・被引用数・著者の肩書きや所属の名声・受賞歴で"
    "加点しないこと。ジャーナルや、時間のかかる被引用数によらない、"
    "内容そのものへの評価として判断すること。AI使用の開示の有無も"
    "評価に反映しないこと。\n\n")

# 種別（track）。プレスリリースだけは別経路・別項目で、他と混ぜない。
# 未知の種別も受け付け（拡張可能）、通常経路で評価して種別名を保持する。
KNOWN_TRACKS = ("research_paper", "paper", "preprint", "masters_thesis",
                "free_research", "press_release", "other")


def _metadata_block(display):
    """得点付けプロンプトへ入れる場合のメタデータ文（AI開示・連絡先は除外）。"""
    labels = (("authors_display", "著者"), ("affiliations_display", "所属"),
              ("venue_display", "掲載誌"), ("cited_by_count", "被引用数"),
              ("doi", "DOI"), ("arxiv_id", "arXiv ID"),
              ("publication_status", "出版状態"))
    lines = []
    for key, label in labels:
        val = (display or {}).get(key)
        if val not in (None, "", []):
            lines.append("%s: %s" % (label, val))
    return ("参考情報（加点材料ではない）:\n" + "\n".join(lines) + "\n\n") \
        if lines else ""


def build_evaluation_input(submission, config):
    """Submission から評価入力と入力スナップショットを作る。

    実サービス（evaluation_mode="service"、既定）では、AI/プログラムは
    ジャーナルの全情報（display 含む）を取得してよい。ここで制限するのは
    「得点付けプロンプトに入れるもの」だけであり、情報取得そのものでは
    ない。既定ではメタデータをプロンプトに入れず、内容で得点付ける。
    include_metadata_in_prompts=true の場合のみメタデータを入れ、その
    場合も加点禁止を明記する。

    学習・答え合わせ（evaluation_mode="blind_backtest"）では、著者・
    掲載誌・被引用数等を厳密に伏せる（include_metadata_in_prompts は
    無視される）。これは新規論文の15年後を予測させる訓練のための制限。

    AI使用開示は、どのモードでも得点付け入力から除去する。
    """
    content = submission.get("content") or {}
    display = submission.get("display") or {}
    mode = config.get("evaluation_mode", "service")
    if mode not in ("service", "blind_backtest"):
        raise ValueError("evaluation_mode は service / blind_backtest の"
                         "どちらか: %r" % (mode,))
    strict = (mode == "blind_backtest")
    include_metadata = bool(config.get("include_metadata_in_prompts")) \
        and not strict
    parts = [content.get("title"), content.get("abstract"),
             (content.get("full_text") or "")[:config["max_input_chars"]]]
    raw = "\n\n".join(p for p in parts if p).strip()
    if not raw:
        raise ValueError("content が空です（title/abstract/full_text のいずれか必須）")
    cleaned, removed, warnings = blind_text(raw, strict=strict)
    metadata_block = _metadata_block(display) if include_metadata else ""
    scoring_text = (metadata_block + cleaned)[:config["max_scoring_chars"]]
    snapshot = {
        "evaluation_mode": mode,
        "information_access": (
            "blind_backtest: 学習・答え合わせのため著者・掲載誌・被引用数等を"
            "伏せた" if strict else
            "service: ジャーナルの全情報を取得可能（取得制限なし）"),
        "metadata_available_fields": sorted(display.keys()),
        "metadata_included_in_scoring_prompt": include_metadata,
        "scoring_input_fields": ["content.title", "content.abstract",
                                 "content.full_text"]
        + (["display（参考情報として）"] if include_metadata else []),
        "ai_use_disclosure_in_scoring_input": False,
        "removed_from_scoring_input": removed,
        "warnings": warnings,
        "note": "得点は掲載誌の格・被引用数・著者の肩書きに依存させない。"
                "AI使用開示は記録のみで評価に未反映。",
    }
    return {"blinded_text": cleaned,
            "scoring_text": scoring_text,
            "title": content.get("title"), "field": content.get("field"),
            "year": content.get("year"),
            "removed": removed, "warnings": warnings,
            "input_snapshot": snapshot}


# --------------------------------------------------------------------------
# 第2層の部品
# --------------------------------------------------------------------------
def _sig(x, digits=4):
    if x == 0:
        return 0.0
    return round(x, digits - 1 - int(math.floor(math.log10(abs(x)))))


def _load_vocabulary():
    with open(os.path.join(DATA_DIR, "vocabulary.json"), encoding="utf-8") as f:
        data = json.load(f)
    tags = []
    for lst in data.get("canonical_vocabulary", {}).values():
        tags.extend(lst)
    return sorted(set(tags))


def _citation_prediction(provider, config, field, scoring_text):
    prompt = SCORE_INDEPENDENCE_INSTRUCTION + \
        load_prompt("citation_prediction", config) \
        .replace("{field}", field or "unknown") \
        .replace("{abstract}", scoring_text)
    runs_n = int(config["prediction_runs"])
    with ThreadPoolExecutor(max_workers=runs_n) as ex:
        runs = [r for r, _ in ex.map(
            lambda _: provider.call(prompt, "citation_prediction"),
            range(runs_n)) if r]
    preds = []
    for r in runs:
        try:
            preds.append(float(r["predicted_citations_15y"]))
        except Exception:
            pass
    if not preds:
        return None
    eps = 0.01
    logs = [math.log10(p + eps) for p in preds]
    geomean = max(0.0, 10 ** (sum(logs) / len(logs)) - eps)
    return {
        "score": _sig(geomean),
        "definition": "15年後引用数予測（小数可、満点なし）+ α",
        "predicted_citations_15y_geometric_mean": _sig(geomean),
        "predicted_citations_15y_runs": preds,
        "low_estimate_median": statistics.median(
            [float(r.get("low_estimate", 0)) for r in runs]),
        "high_estimate_median": statistics.median(
            [float(r.get("high_estimate", 0)) for r in runs]),
        "rationales": [str(r.get("rationale", "")) for r in runs],
        "alpha_total": 0,
        "alpha_note": "α（最先端・将来性等のボーナス）は現状計算できず0。"
                      "推測で付けていない。掲載誌の格による加点はしない。",
        "review_flag": (max(logs) - min(logs)) >= 1.0,
        "review_flag_rule": "予測の対数範囲が1.0以上（約10倍の開き）",
        "runs": len(preds),
    }


def _internal_scoring(provider, config, scoring_text, vocab):
    """内部軸スコア（0〜100、内部データ。最終評価として表示しない）。"""
    prompt = SCORE_INDEPENDENCE_INSTRUCTION + \
        load_prompt("internal_scoring", config) \
        .replace("{vocab}", ", ".join(vocab)) \
        .replace("{abstract}", scoring_text)
    runs_n = int(config["internal_scoring_runs"])
    with ThreadPoolExecutor(max_workers=runs_n) as ex:
        runs = [r for r, _ in ex.map(
            lambda _: provider.call(prompt, "internal_scoring"),
            range(runs_n)) if r]
    if not runs:
        return None
    axes = ["total_score", "novelty_score", "bottleneck_score",
            "root_relevance_score", "synergy_score", "field_usefulness_score",
            "social_impact_score", "beneficiary_score",
            "isolation_novelty_score"]
    summary = {}
    for axis in axes:
        vals = [float(r[axis]) for r in runs if r.get(axis) is not None]
        if vals:
            summary[axis] = {
                "mean": round(sum(vals) / len(vals), 2),
                "median": statistics.median(vals),
                "range": round(max(vals) - min(vals), 2), "runs": vals}
    tag_counts = {}
    for r in runs:
        for t in set(r.get("element_tags", [])):
            if t in set(vocab):
                tag_counts[t] = tag_counts.get(t, 0) + 1
    threshold = 3 if runs_n >= 5 else (runs_n // 2 + 1)
    formal_tags = sorted(t for t, c in tag_counts.items() if c >= threshold)
    flags = [a for a, s in summary.items()
             if s["range"] >= 20 or abs(s["mean"] - s["median"]) >= 5]
    return {"axes": summary, "formal_tags_from_scoring": formal_tags,
            "tag_counts": tag_counts, "review_flag_axes": flags,
            "runs": len(runs),
            "note": "内部データ。最終評価は citation prediction + α であり、"
                    "この0〜100点を最終表示に使わないこと。"}


def _tagging(provider, config, scoring_text, vocab):
    prompt = load_prompt("tagging", config) \
        .replace("{vocab}", ", ".join(vocab)) \
        .replace("{abstract}", scoring_text)
    parsed, _ = provider.call(prompt, "tagging")
    if not parsed:
        return {"element_tags": [], "tag_evidence": [], "tag_roles": {},
                "tag_role_evidence": {}, "omitted_concepts": []}
    tags = [t for t in parsed.get("element_tags", []) if t in set(vocab)][:10]
    roles = {k: v for k, v in (parsed.get("tag_roles") or {}).items()
             if k in tags and v in ("resolves", "has", "mixed", "unknown")}
    return {"element_tags": tags,
            "tag_evidence": parsed.get("tag_evidence", []),
            "tag_roles": roles,
            "tag_role_evidence": parsed.get("tag_role_evidence", {}),
            "omitted_concepts": parsed.get("omitted_concepts", []),
            "tag_roles_note": "has/resolves 区別は設計メモ実装の実験的フィールド。"
                              "要旨のみでは has 側が判定しにくい。"}


# --------------------------------------------------------------------------
# 第3層の部品
# --------------------------------------------------------------------------
def _placement(provider, config, corpus, title, scoring_text, year,
               submission_id):
    candidates = corpus.bm25_candidates(
        title or "", scoring_text, top_k=int(config["similar_candidates"]),
        year=year, exclude_title=title)
    weights = config.get("similar_weights",
                         {"sure": 1.0, "possible": 0.5, "candidate": 0.25})
    base = [{"schema_version": SCHEMA_VERSION, "id": c.get("id"),
             "title": c.get("title"), "year": c.get("year"),
             "field": c.get("field"),
             "final_evaluation": c.get("final_evaluation"),
             "bm25_score": c.get("bm25_score"), "relation": "candidate",
             "weight": weights["candidate"]} for c in candidates]
    method = "bm25_only (候補なし)" if not candidates else None
    parsed = None
    if candidates and (provider.mock or getattr(provider, "api_key", None)):
        lines = ["[%d] %s (%s)\n%s" % (
            i, c.get("title"), c.get("year"),
            compress_abstract(c.get("abstract", "")))
            for i, c in enumerate(candidates, 1)]
        prompt = load_prompt("similar_confirm", config) \
            .replace("{new_paper}", "%s (%s)\n%s" % (
                title or "(no title)", year or "?",
                compress_abstract(scoring_text))) \
            .replace("{candidates}", "\n\n".join(lines))
        try:
            parsed, _ = provider.call(prompt, "similar_confirm")
        except ApiUnavailable:
            parsed = None
    if candidates and not parsed:
        method = "bm25_only (AI確認なし)"
        similar = base
    elif candidates:
        sure, possible = set(parsed.get("sure", [])), set(parsed.get("possible", []))
        similar = []
        for i, item in enumerate(base, 1):
            if i in sure:
                similar.append({**item, "relation": "sure",
                                "weight": weights["sure"]})
            elif i in possible:
                similar.append({**item, "relation": "possible",
                                "weight": weights["possible"]})
        similar.sort(key=lambda x: (0 if x["relation"] == "sure" else 1,
                                    -(x["bm25_score"] or 0)))
        method = "bm25_candidates_top%d + ai_confirm (sure/possible)" \
            % len(candidates)
    else:
        similar = []
    edges = [{"schema_version": SCHEMA_VERSION,
              "source_id": submission_id or "new_paper",
              "target_id": s["id"], "relation": "predicted_cites",
              "weight": s["weight"], "confidence": s["relation"],
              "origin": method} for s in similar]
    synergy = corpus.synergy_proposals(edges) if edges else []
    metrics = corpus.position_metrics(submission_id, edges)
    return {"similar_papers": similar, "similar_papers_method": method,
            "placement_edges": edges, "synergy_proposals": synergy,
            "position_metrics": metrics}


# --------------------------------------------------------------------------
# 評価本体
# --------------------------------------------------------------------------
def evaluate_submission(submission, config=None, provider=None, mock=False,
                        corpus=None):
    """Submission（schemas/submission.schema.json）→ EvaluationResult。"""
    config = config or load_config()
    provider = provider or make_provider(config, mock=mock)
    corpus = corpus or get_corpus()
    track = submission.get("track", "preprint")
    ev_input = build_evaluation_input(submission, config)
    result = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_id": None,
        "submission_id": submission.get("submission_id"),
        "track": track, "status": "evaluating",
        "mock": bool(getattr(provider, "mock", False)),
        "model": getattr(provider, "model", None),
        "prompt_versions": config.get("prompt_versions", {}),
        "input_snapshot": ev_input["input_snapshot"],
        # 後方互換エイリアス（正規形は input_snapshot）
        "blinding": {"removed": ev_input["removed"],
                     "warnings": ev_input["warnings"],
                     "note": "正規形は input_snapshot を参照。実サービスでは"
                             "全情報取得可。ブラインドは学習・答え合わせ用。"
                             "AI開示は除去・記録のみで評価に未反映。"},
        "layer1_truth_check": None, "layer2_value": None,
        "layer3_network": None, "press_release_evaluation": None,
        "usage": [],
    }

    if track == "press_release":
        prompt = load_prompt("press_release", config).replace(
            "{text}", ev_input["blinded_text"][:config["max_truth_check_chars"]])
        parsed, _ = provider.call(prompt, "press_release")
        result["press_release_evaluation"] = {
            **(parsed or {"verdict": "uncertain"}),
            "experimental": True,
            "note": "プレスリリース専用・実験的評価。論文・修士論文・自由研究等の"
                    "最終評価と混ぜない・平均しない・順位を共有しない。"}
        result["layer3_network"] = _placement(
            provider, config, corpus, ev_input["title"],
            ev_input["scoring_text"], ev_input["year"],
            submission.get("submission_id"))
        result["status"] = "evaluated"
        result["usage"] = provider.usage_log
        return result

    # 第1層: 真実チェック
    prompt = load_prompt("truth_check", config).replace(
        "{text}", ev_input["blinded_text"][:config["max_truth_check_chars"]])
    parsed, _ = provider.call(prompt, "truth_check")
    truth = parsed or {"verdict": "uncertain",
                       "reasons": ["判定を取得できませんでした"]}
    truth["retry_procedure"] = (
        "uncertain は全文抜粋で再判定、fail は同一条件で1回再試行して"
        "根拠を保持し、救済は修正版の再提出+再評価のみ。1回で確定させない。")
    result["layer1_truth_check"] = truth

    # 第3層は真実チェック結果によらず出す
    result["layer3_network"] = _placement(
        provider, config, corpus, ev_input["title"],
        ev_input["scoring_text"], ev_input["year"],
        submission.get("submission_id"))

    if truth.get("verdict") != "pass":
        result["status"] = ("truth_check_uncertain"
                            if truth.get("verdict") == "uncertain"
                            else "truth_check_failed")
        result["layer2_value"] = {
            "final_evaluation": None,
            "note": "真実チェックが pass でないため最終評価は付けていない。"}
        result["usage"] = provider.usage_log
        return result

    # 第2層: 最終評価 + 内部軸 + タグ
    vocab = _load_vocabulary()
    final = _citation_prediction(provider, config, ev_input["field"],
                                 ev_input["scoring_text"])
    internal = _internal_scoring(provider, config, ev_input["scoring_text"],
                                 vocab)
    tagging = _tagging(provider, config, ev_input["scoring_text"], vocab)
    result["layer2_value"] = {
        "final_evaluation": final,
        "internal_scores": internal,
        "element_tags": tagging["element_tags"],
        "tag_evidence": tagging["tag_evidence"],
        "tag_roles": tagging["tag_roles"],
        "tag_role_evidence": tagging["tag_role_evidence"],
        "omitted_concepts": tagging["omitted_concepts"],
        "tag_roles_note": tagging.get("tag_roles_note"),
    }
    result["status"] = "evaluated"
    result["usage"] = provider.usage_log
    return result


def evaluate_paper(title=None, abstract=None, full_text=None, pdf_path=None,
                   field=None, year=None, category="preprint",
                   client=None, mock=False, config=None, corpus=None,
                   prediction_runs=None, similar_top_k=None):
    """簡易API: 論文1本 → EvaluationResult（旧インターフェース互換）。"""
    config = config or load_config()
    if prediction_runs:
        config = {**config, "prediction_runs": prediction_runs}
    if similar_top_k:
        config = {**config, "similar_candidates": similar_top_k}
    input_kind = "abstract"
    if pdf_path:
        full_text, extractor = extract_pdf_text(pdf_path)
        input_kind = "pdf:" + extractor
    submission = {
        "schema_version": SCHEMA_VERSION, "track": category,
        "display": {"title": title},
        "content": {"title": title, "abstract": abstract,
                    "full_text": full_text, "field": field, "year": year},
    }
    result = evaluate_submission(submission, config=config,
                                 provider=client, mock=mock, corpus=corpus)
    result["input_kind"] = input_kind
    # 旧形式の便宜フィールド（正規形は layer1/2/3）
    result["truth_check"] = result["layer1_truth_check"]
    result["final_evaluation"] = (result["layer2_value"] or {}).get(
        "final_evaluation")
    result["element_tags"] = (result["layer2_value"] or {}).get(
        "element_tags", [])
    result["similar_papers"] = (result["layer3_network"] or {}).get(
        "similar_papers", [])
    result["similar_papers_method"] = (result["layer3_network"] or {}).get(
        "similar_papers_method")
    return result
