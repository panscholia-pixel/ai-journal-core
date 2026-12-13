"""設定: config.json + 環境変数。コードにモデル名・回数・足切りを埋め込まない。"""
import json
import os

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    path = path or os.environ.get("AI_JOURNAL_CONFIG") or os.path.join(
        PKG_DIR, "config.json")
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    # 環境変数による上書き（秘密情報はここでは扱わない）
    if os.environ.get("AI_JOURNAL_MODEL"):
        cfg["model"] = os.environ["AI_JOURNAL_MODEL"]
    if os.environ.get("AI_JOURNAL_PROVIDER"):
        cfg["provider"] = os.environ["AI_JOURNAL_PROVIDER"]
    # 情報アクセス方針: service（実サービス既定・全情報取得可）/
    # blind_backtest（学習・答え合わせ用に著者・掲載誌・被引用数等を伏せる）
    if os.environ.get("AI_JOURNAL_EVALUATION_MODE"):
        cfg["evaluation_mode"] = os.environ["AI_JOURNAL_EVALUATION_MODE"]
    if os.environ.get("AI_JOURNAL_INCLUDE_METADATA"):
        cfg["include_metadata_in_prompts"] = \
            os.environ["AI_JOURNAL_INCLUDE_METADATA"].lower() in \
            ("1", "true", "yes")
    for key, env in (("prediction_runs", "AI_JOURNAL_PREDICTION_RUNS"),
                     ("internal_scoring_runs", "AI_JOURNAL_INTERNAL_RUNS"),
                     ("similar_candidates", "AI_JOURNAL_SIMILAR_CANDIDATES")):
        if os.environ.get(env):
            cfg[key] = int(os.environ[env])
    cfg["_config_path"] = path
    return cfg
