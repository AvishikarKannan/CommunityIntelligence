"""api.py — FastAPI server for the Stack Overflow Intelligence engine."""

import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from so_client import SOClient
from profile_evaluator import ProfileEvaluator
from intelligence_engine import IntelligenceEngine
from synthesizer import Synthesizer
from gemini_synthesizer import GeminiSynthesizer
from github_client import GHClient
from layers.layer1_ui import router as v2_router

app = FastAPI(title="Community Intelligence for Developers")
app.include_router(v2_router)


class SearchRequest(BaseModel):
    query: str
    api_key: str | None = None


class GHSearchRequest(BaseModel):
    query: str
    gh_token: str | None = None
    gemini_api_key: str | None = None


@app.get("/", response_class=HTMLResponse)
async def root():
    path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    with open(path, encoding="utf-8") as f:
        return f.read()


@app.get("/compare", response_class=HTMLResponse)
async def compare():
    path = os.path.join(os.path.dirname(__file__), "static", "compare.html")
    with open(path, encoding="utf-8") as f:
        return f.read()


@app.get("/ai-dashboard", response_class=HTMLResponse)
async def ai_dashboard():
    path = os.path.join(os.path.dirname(__file__), "static", "ai_dashboard.html")
    with open(path, encoding="utf-8") as f:
        return f.read()


@app.get("/human-eval", response_class=HTMLResponse)
async def human_eval():
    path = os.path.join(os.path.dirname(__file__), "static", "human_eval.html")
    with open(path, encoding="utf-8") as f:
        return f.read()


@app.get("/github", response_class=HTMLResponse)
async def github_dashboard():
    path = os.path.join(os.path.dirname(__file__), "static", "github.html")
    with open(path, encoding="utf-8") as f:
        return f.read()


@app.get("/combined", response_class=HTMLResponse)
async def combined_dashboard():
    path = os.path.join(os.path.dirname(__file__), "static", "combined.html")
    with open(path, encoding="utf-8") as f:
        return f.read()




@app.get("/api/benchmark")
async def get_benchmark():
    """Return cached benchmark results if they exist."""
    results_path = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
    if not os.path.exists(results_path):
        raise HTTPException(status_code=404, detail="No benchmark results yet. Run: python benchmark.py")
    with open(results_path, encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/benchmark/run")
async def run_benchmark_api(queries: list[str] = None):
    """Run benchmark live via API (slow — ~30s)."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from benchmark import run_benchmark, BENCHMARK_QUERIES
    q = queries or BENCHMARK_QUERIES
    results = run_benchmark(q)
    results_path = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        import json as _json
        _json.dump(results, f, indent=2)
    return results


@app.post("/api/search")
async def search(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        client = SOClient()
        result = client.search(req.query)

        if not result.answers:
            return {
                "query": req.query,
                "headline": f"No Stack Overflow answers found for '{req.query}'.",
                "overall_confidence": 0,
                "overall_confidence_label": "Low",
                "questions_covered": result.question_urls,
                "total_voices": 0,
                "tags": [],
                "insights": [],
                "errors": result.errors,
            }

        evaluator   = ProfileEvaluator()
        evaluated   = evaluator.evaluate(result.answers)

        engine      = IntelligenceEngine()
        report      = engine.analyze(
            query=req.query,
            evaluated=evaluated,
            questions=result.question_urls,
            errors=result.errors,
        )

        synthesizer = Synthesizer()
        answer      = synthesizer.synthesize(report)
        return answer.to_dict()

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/gemini/synthesize")
async def gemini_synthesize(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        client = SOClient()
        result = client.search(req.query)

        evaluator = ProfileEvaluator()
        evaluated = evaluator.evaluate(result.answers) if result.answers else []

        engine = IntelligenceEngine()
        report = engine.analyze(
            query=req.query,
            evaluated=evaluated,
            questions=result.question_urls,
            errors=result.errors,
        )

        gemini_synth = GeminiSynthesizer(api_key=req.api_key)
        synthesized_dashboard = gemini_synth.synthesize(
            query=req.query,
            report=report,
            evaluated=evaluated,
        )
        return synthesized_dashboard

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))



# ── GitHub Intelligence ───────────────────────────────────────────────────────

@app.post("/api/github/search")
async def github_search(req: GHSearchRequest):
    """Fetch and synthesize GitHub issues for a query."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        import asyncio
        from concurrent.futures import ThreadPoolExecutor

        def run_gh():
            client = GHClient(token=req.gh_token)
            result = client.search(req.query)

            if not result.comments:
                return {
                    "query": req.query,
                    "source": "GitHub Issues",
                    "total_issues_scraped": result.total_issues_scraped,
                    "issue_urls": result.issue_urls,
                    "errors": result.errors,
                    "insights": [],
                    "top_contributors": [],
                    "common_labels": [],
                    "resolution_rate": 0,
                    "summary": f"No GitHub issues found for '{req.query}'. Try different terms.",
                    "executive_verdict": {
                        "headline": f"No GitHub data for '{req.query}'",
                        "verdict_summary": "No issues or comments found.",
                        "confidence_rating": "Low",
                        "confidence_score": 0.0,
                        "primary_recommendation": "Broaden search terms",
                        "community_consensus_status": "No Data",
                    },
                    "decision_flowchart": [],
                    "solution_matrix": [],
                    "code_blueprints": [],
                    "credibility_radar": {"summary": "", "top_contributor": "N/A", "total_rep_represented": 0, "accepted_ratio_signal": "N/A"},
                    "pitfalls_and_antipatterns": [],
                }

            from github_evaluator import GHProfileEvaluator
            evaluator = GHProfileEvaluator()
            evaluated = evaluator.evaluate(result.comments)

            from github_synthesizer import GHSynthesizer
            synth = GHSynthesizer(api_key=req.gemini_api_key)
            return synth.synthesize(query=req.query, result=result, evaluated=evaluated)

        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor(max_workers=1) as executor:
            payload = await asyncio.wait_for(
                loop.run_in_executor(executor, run_gh),
                timeout=45.0,
            )
        return payload

    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="GitHub search timed out. Try a more specific query or add a GitHub token to increase rate limits.")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Combined SO + GitHub Intelligence ────────────────────────────────────────

@app.post("/api/combined/search")
async def combined_search(req: GHSearchRequest):
    """Run SO and GitHub searches in parallel and merge results."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    loop = asyncio.get_event_loop()
    executor = ThreadPoolExecutor(max_workers=2)

    errors: list[str] = []

    # ── Stack Overflow leg ────────────────────────────────────────────────────
    def run_so():
        try:
            so_client = SOClient()
            so_result = so_client.search(req.query)
            evaluator = ProfileEvaluator()
            evaluated = evaluator.evaluate(so_result.answers) if so_result.answers else []
            engine = IntelligenceEngine()
            report = engine.analyze(
                query=req.query,
                evaluated=evaluated,
                questions=so_result.question_urls,
                errors=so_result.errors,
            )
            gemini_synth = GeminiSynthesizer(api_key=req.gemini_api_key)
            return gemini_synth.synthesize(query=req.query, report=report, evaluated=evaluated)
        except Exception as exc:
            errors.append(f"SO error: {exc}")
            return None

    # ── GitHub leg ────────────────────────────────────────────────────────────
    def run_gh():
        try:
            gh_client = GHClient(token=req.gh_token)
            gh_result = gh_client.search(req.query)
            if not gh_result.comments:
                errors.extend(gh_result.errors)
                return None
            from github_evaluator import GHProfileEvaluator
            evaluator = GHProfileEvaluator()
            evaluated = evaluator.evaluate(gh_result.comments)
            from github_synthesizer import GHSynthesizer
            synth = GHSynthesizer(api_key=req.gemini_api_key)
            return synth.synthesize(query=req.query, result=gh_result, evaluated=evaluated)
        except Exception as exc:
            errors.append(f"GitHub error: {exc}")
            return None

    so_data, gh_data = await asyncio.gather(
        loop.run_in_executor(executor, run_so),
        loop.run_in_executor(executor, run_gh),
    )

    return {
        "query": req.query,
        "errors": errors,
        "stackoverflow": so_data,
        "github": gh_data,
    }
