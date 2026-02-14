import pytest
from app.main import _diversify_recommendations, _apply_recency_boost
import datetime

def test_diversification_respects_caps():
    """Ensure no category dominates the results beyond the cap if other options exist."""
    # k=10 -> cap = 3
    k = 10
    
    # 10 items from 4 different categories (40 total)
    candidates = []
    for cat in ["Tech", "Politics", "Cooking", "Science"]:
        for i in range(10):
            candidates.append({
                "item_id": f"{cat}_{i}", 
                "category": cat, 
                "score": 1.0 - i/100
            })
    
    # Sort by score to simulate model output
    candidates.sort(key=lambda x: x["score"], reverse=True)
    
    diversified = _diversify_recommendations(candidates, k)
    
    assert len(diversified) == k
    counts = {}
    for item in diversified:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    
    # Each category should have at most 3 items
    for cat, count in counts.items():
        assert count <= 3, f"Category {cat} exceeded cap of 3 with {count} items"

def test_diversification_backfills_properly():
    """Ensure we still get K items even if we have to reuse capped categories."""
    k = 5
    # cap = 2
    # Only two categories available
    candidates = (
        [{"item_id": f"t{i}", "category": "Tech", "score": 1.0 - i/100} for i in range(10)] +
        [{"item_id": f"p{i}", "category": "Politics", "score": 0.1} for i in range(1)]
    )
    
    diversified = _diversify_recommendations(candidates, k)
    
    assert len(diversified) == k
    # Should have 2 Tech (cap) + 1 Politics + 2 more Tech (backfilled)
    categories = [item["category"] for item in diversified]
    assert categories.count("Tech") == 4
    assert categories.count("Politics") == 1

def test_recency_boost_math():
    now = datetime.datetime.now()
    old_date = now - datetime.timedelta(days=30)
    candidates = [
        {"item_id": "old", "publish_date": old_date.isoformat(), "score": 0.9},
        {"item_id": "new", "publish_date": now.isoformat(), "score": 0.8}
    ]
    boosted = _apply_recency_boost(candidates)
    assert boosted[0]["item_id"] == "new"
