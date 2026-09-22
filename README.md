# Stack Overflow Intelligence

A community intelligence engine that searches Stack Overflow, evaluates contributor credibility, and synthesizes evidence-backed answers with confidence indicators and source attribution.

## What it does

1. **Searches** Stack Overflow for your query — pulls top-voted questions and answers
2. **Evaluates** each contributor using a credibility score based on answer votes, reputation, accepted status, and badges
3. **Clusters** similar answers to detect community consensus
4. **Synthesizes** a headline answer with confidence percentage and full source attribution
5. **AI Synthesis**: Uses **Gemini AI** (`gemini_synthesizer.py`) to transform community data into visual decision flowcharts, solution matrices, code blueprints, and anti-pattern alerts
6. **Displays** everything in clean interactive web UIs (`/`, `/compare`, `/ai-dashboard`)

## Credibility Formula

```
Credibility = (Answer Votes  × 0.35)
            + (Reputation    × 0.25)
            + (Accepted      × 0.15)
            + (Gold Badges   × 0.10)
            + (Total Answers × 0.10)
            + (Silver Badges × 0.05)
```

Each value is log-normalized to 0–1 before multiplying.

## Tiers

| Score | Tier |
|-------|------|
| ≥ 65% | Expert |
| ≥ 45% | Trusted |
| ≥ 25% | Regular |
| < 25% | Novice |

## Setup

```bash
pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8001
```

Then open:
- Main Search: [http://127.0.0.1:8001](http://127.0.0.1:8001)
- Benchmark Study: [http://127.0.0.1:8001/compare](http://127.0.0.1:8001/compare)
- **Gemini AI Dashboard**: [http://127.0.0.1:8001/ai-dashboard](http://127.0.0.1:8001/ai-dashboard)

## Project structure

```
stackoverflow_intelligence/
├── api.py                  # FastAPI server & endpoints
├── config.py               # Weights, thresholds, Gemini model settings
├── gemini_synthesizer.py   # Gemini AI synthesis & visual JSON generator
├── so_client.py            # Stack Exchange API client
├── profile_evaluator.py    # Contributor credibility scoring
├── intelligence_engine.py  # Clustering and consensus detection
├── synthesizer.py          # Answer synthesis and confidence scoring
├── static/index.html       # Web UI (Search)
├── static/compare.html     # Web UI (Comparative Study)
├── static/ai_dashboard.html# Web UI (Gemini AI Intelligence Dashboard)
└── requirements.txt
```

