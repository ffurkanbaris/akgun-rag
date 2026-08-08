"""Small, non-persistent corpus used only by the anonymous product demo."""

from __future__ import annotations

import re
from typing import Any

DEMO_CHUNKS: list[dict[str, Any]] = [
    {
        "source": "Demo Çalışan Rehberi",
        "page": 2,
        "chunk_id": 0,
        "text": "Esnek çalışma düzeninde ekip üyeleri haftada en az iki gün ortak çalışma saatlerinde çevrim içi olmalıdır. Ortak saatler hafta içi 10.00 ile 16.00 arasındadır.",
    },
    {
        "source": "Demo Çalışan Rehberi",
        "page": 5,
        "chunk_id": 1,
        "text": "Yıllık izin talebi planlanan başlangıç tarihinden en az on iş günü önce yönetici onayına gönderilir. Acil durumlar İnsan ve Kültür ekibi tarafından ayrı değerlendirilir.",
    },
    {
        "source": "Demo Güvenlik Notu",
        "page": 3,
        "chunk_id": 0,
        "text": "Müşteri verileri yalnızca yetkili araçlarda saklanır. Kişisel e-posta, kişisel bulut depolama alanları ve herkese açık bağlantılar müşteri verisi paylaşımı için kullanılamaz.",
    },
]


def select_demo_chunks(question: str, limit: int = 3) -> list[dict[str, Any]]:
    """Return deterministic lexical matches without storing visitor data."""
    terms = set(re.findall(r"[\wçğıöşü]{3,}", question.lower()))
    ranked = []
    for chunk in DEMO_CHUNKS:
        haystack = f"{chunk['source']} {chunk['text']}".lower()
        score = sum(term in haystack for term in terms)
        ranked.append({**chunk, "score": float(score), "rerank_score": float(score)})
    return sorted(ranked, key=lambda item: item["score"], reverse=True)[:limit]
