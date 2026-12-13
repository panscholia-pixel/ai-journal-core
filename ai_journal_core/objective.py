"""客観点数（研究・答え合わせ専用モジュール）。

過去論文について、被引用数等の外部データから「15年後引用数」の客観値を
計算する。AIの予測精度を測るための物差しであり、公開得点ではない。
客観点数の材料（被引用数・掲載誌・受賞）を得点付けの加点材料にしてはいけない。
学習・答え合わせ（blind_backtest）ではこれらを伏せる。実サービスでの情報取得自体は制限しない。

式（草案 v2、パラメータは仮置き・config.json で変更可能）:
  objective = base_15y + venue_bonus + frontier_bonus + award + future
  base_15y: 年齢15年以上は年別被引用数から15年時点を再構成。
            未満は直近3年の平均ペースで線形継続（方法A）。
  frontier_bonus = base * alpha * max(0, 2p-1)
                   p = citation_normalized_percentile（無ければ計算不可=None）
"""


def base_15y(cited_by_count, publication_year, current_year,
             counts_by_year=None):
    age = current_year - publication_year
    if age >= 15 and counts_by_year:
        total = sum(c for y, c in counts_by_year.items()
                    if y <= publication_year + 15)
        return float(total), "reconstructed_at_15y"
    if counts_by_year:
        complete = sorted(y for y in counts_by_year if y < current_year)
        recent = complete[-3:]
        pace = (sum(counts_by_year[y] for y in recent) / len(recent)
                if recent else 0.0)
    else:
        pace = cited_by_count / max(1, age)
    remaining = max(0, 15 - age)
    return float(cited_by_count + pace * remaining), "linear_recent3y"


def objective_score(cited_by_count, publication_year, current_year,
                    counts_by_year=None, percentile=None,
                    venue_tier=None, config=None):
    cfg = (config or {}).get("objective", {})
    alpha = cfg.get("frontier_alpha", 0.5)
    venue_table = cfg.get("venue_bonus", {"high": 100, "mid": 30, "low": 0})
    base, method = base_15y(cited_by_count, publication_year, current_year,
                            counts_by_year)
    frontier = None
    if percentile is not None:
        frontier = base * alpha * max(0.0, 2 * percentile - 1)
    venue = venue_table.get(venue_tier, 0) if venue_tier else 0
    total = None if frontier is None else base + frontier + venue
    return {
        "schema_version": "1.0.0",
        "kind": "objective_score_research_only",
        "base_15y": base, "base_method": method,
        "frontier_bonus": frontier, "venue_bonus": venue,
        "award_bonus": 0, "future_bonus": 0,
        "objective_total": total,
        "note": "答え合わせ専用。公開得点と混ぜない。パラメータは草案の仮置き。"
                "frontier が None の場合は合計も None（推測で埋めない）。",
    }
