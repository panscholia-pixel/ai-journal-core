#!/usr/bin/env python3
"""スモーク＋契約テスト: python3 tests/test_smoke.py （APIキー不要・モック）"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ai_journal_core import (MemoryStorage, blind_text,
                             build_evaluation_input, evaluate_paper,
                             evaluate_submission, get_corpus, load_config,
                             objective_score)


def check_schema(name, obj):
    """JSON Schemaの必須項目・schema_version・列挙だけを軽量検証する。"""
    schema = json.load(open(os.path.join(ROOT, "schemas", name),
                            encoding="utf-8"))
    for key in schema.get("required", []):
        assert key in obj, "%s missing %s" % (name, key)
    assert obj.get("schema_version") == "1.0.0", name
    for key, spec in schema.get("properties", {}).items():
        if key in obj and "enum" in spec:
            assert obj[key] in spec["enum"], (name, key, obj[key])


def main():
    config = load_config()
    # ブラインド前処理
    text = ("Title\nContact: someone@example.ac.jp\n"
            "Code: https://github.com/someuser/repo and github.com/someuser/x\n"
            "Abstract body about self-avoiding walks.\n"
            "Acknowledgements\nWe thank everyone. ChatGPT was used.\n")
    blinded, removed, _ = blind_text(text)
    assert "example.ac.jp" not in blinded and "github.com" not in blinded
    assert "ChatGPT" not in blinded and removed
    print("blind_text ok, removed:", len(removed))

    # 情報アクセス方針: 実サービス既定は全情報取得可、得点付けは内容のみ
    submission = {
        "schema_version": "1.0.0", "track": "preprint", "status": "pending",
        "display": {"title": "T", "authors_display": ["Secret Author"],
                    "affiliations_display": ["Secret University"],
                    "ai_use_disclosure": "ChatGPT used"},
        "content": {"title": "Self-avoiding walks",
                    "abstract": "We prove a bound for self-avoiding walks "
                                "on the square lattice.",
                    "field": "math", "year": 2026}}
    check_schema("submission.schema.json", submission)
    # 実サービス既定: 全情報取得可。ただし得点付けプロンプトにメタデータは
    # 既定で入れず、AI開示は常に入れない。入力はスナップショットに残る。
    ev_input = build_evaluation_input(submission, config)
    snap = ev_input["input_snapshot"]
    assert snap["evaluation_mode"] == "service"
    assert "authors_display" in snap["metadata_available_fields"]
    assert snap["metadata_included_in_scoring_prompt"] is False
    assert "Secret" not in ev_input["scoring_text"]
    assert "ChatGPT" not in ev_input["scoring_text"]
    # 設定でメタデータをプロンプトに入れることもできる（加点禁止を明記）
    cfg_meta = {**config, "include_metadata_in_prompts": True}
    ev_meta = build_evaluation_input(submission, cfg_meta)
    assert "Secret Author" in ev_meta["scoring_text"]
    assert "加点材料ではない" in ev_meta["scoring_text"]
    assert "ChatGPT" not in ev_meta["scoring_text"]  # AI開示は常に入れない
    # 学習・答え合わせ用ブラインド: 設定によらず厳密に伏せる
    cfg_blind = {**config, "evaluation_mode": "blind_backtest",
                 "include_metadata_in_prompts": True}
    ev_blind = build_evaluation_input(submission, cfg_blind)
    assert ev_blind["input_snapshot"]["evaluation_mode"] == "blind_backtest"
    assert ev_blind["input_snapshot"]["metadata_included_in_scoring_prompt"] is False
    assert "Secret" not in ev_blind["scoring_text"]
    print("information-access modes ok (service / metadata opt-in / blind_backtest)")

    corpus = get_corpus()
    assert len(corpus.papers) >= 10 and len(corpus.edges) >= 1  # synthetic sample corpus in public repo
    print("corpus ok:", len(corpus.papers), "papers,",
          len(corpus.edges), "edges")

    # 3層通し（モック）
    result = evaluate_submission(submission, config=config, mock=True)
    check_schema("evaluation_result.schema.json", result)
    assert result["layer1_truth_check"]["verdict"] == "pass"
    final = result["layer2_value"]["final_evaluation"]
    assert final["score"] is not None and final["alpha_total"] == 0
    assert result["layer2_value"]["internal_scores"]["axes"]
    assert result["layer2_value"]["element_tags"]
    net = result["layer3_network"]
    assert net["similar_papers"] and net["placement_edges"]
    assert net["position_metrics"]["basis"] == "predicted_placement_edges"
    for edge in net["placement_edges"]:
        check_schema("network_edge.schema.json", edge)
    for s in net["similar_papers"]:
        check_schema("similar_paper.schema.json", s)
    for s in net["synergy_proposals"]:
        check_schema("synergy_proposal.schema.json", s)
    print("3-layer mock ok: score =", final["score"],
          "similar =", len(net["similar_papers"]),
          "synergy =", len(net["synergy_proposals"]))

    # 種別: 修士論文・自由研究も通常経路で評価し、種別名を保持する
    for kind in ("masters_thesis", "free_research", "research_paper"):
        k_sub = {**submission, "track": kind}
        check_schema("submission.schema.json", k_sub)
        k_result = evaluate_submission(k_sub, config=config, mock=True)
        check_schema("evaluation_result.schema.json", k_result)
        assert k_result["track"] == kind
        assert k_result["layer2_value"]["final_evaluation"]["score"] is not None
        assert k_result["input_snapshot"]["evaluation_mode"] == "service"
    print("kinds ok (masters_thesis / free_research / research_paper)")

    # プレスリリース別項目（実験的、点数を混ぜない）
    pr = {**submission, "track": "press_release"}
    pr_result = evaluate_submission(pr, config=config, mock=True)
    assert pr_result["press_release_evaluation"]["experimental"] is True
    assert pr_result["layer2_value"] is None
    print("press release track ok")

    # 客観点数（研究専用）
    obj = objective_score(100, 2020, 2026, percentile=0.9, venue_tier="mid",
                          config=config)
    assert obj["objective_total"] > obj["base_15y"] > 100
    assert objective_score(100, 2020, 2026)["objective_total"] is None
    print("objective score ok:", obj["objective_total"])

    # ストレージ境界
    storage = MemoryStorage()
    saved = storage.save_submission(dict(submission))
    assert storage.list_submissions("pending")
    ev = storage.save_evaluation(result)
    assert storage.get_evaluation(ev["evaluation_id"])
    storage.add_edges(net["placement_edges"])
    assert storage.neighbors(net["placement_edges"][0]["source_id"])
    print("storage ok")

    # 簡易API互換 + サンプル出力生成
    sample = json.load(open(os.path.join(ROOT, "examples",
                                         "sample_input.json"),
                            encoding="utf-8"))
    simple = evaluate_paper(mock=True, config=config, **sample)
    assert simple["final_evaluation"]["score"] is not None
    print("simple API ok")
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
