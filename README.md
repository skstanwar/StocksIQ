# StocksIQ# 🤖 Stock Prediction AI

> Production-grade multi-agent stock forecasting platform powered by LangGraph, OpenAI, Yahoo Finance, and NewsAPI.ai.

---

## 🏗️ Architecture

```
User Request
     │
     ▼
FastAPI (Rate-Limited + Auth)
     │
     ▼
LangGraph StateGraph
     │
     ├─→ Supervisor Agent       (validate ticker)
     ├─→ Market Data Agent      (Yahoo Finance — price, OHLCV)
     ├─→ News Agent             (NewsAPI.ai — articles + LLM summary)
     ├─→ Sentiment Agent        (LLM — news sentiment scoring)
     ├─→ Technical Agent        (RSI, MACD, BB, SMA, EMA, ATR, OBV)
     ├─→ Fundamental Agent      (P/E, EPS, ROE, D/E, Margins)
     ├─→ Macro Agent            (VIX, Treasury Yields, S&P 500)
     ├─→ Prediction Agent       (Weighted composite + LLM forecast)
     ├─→ Risk Agent             (Volatility, News, Data quality risk)
     └─→ Investment Thesis Agent (Final structured research note)
          │
          ▼
    PostgreSQL (Persist) + Redis (Cache) + LangSmith (Trace)
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- Docker & Docker Compose
- OpenAI API key
- NewsAPI.ai API key

### 1. Clone & Configure

```bash
git clone https://github.com/your-org/stock-prediction-ai
cd stock_prediction_ai
cp .env.example .env
# Edit .env with your API keys
```

### 2. Start with Docker Compose

```bash
docker compose up --build -d
```

Services started:
| Service | Port | Purpose |
|---|---|---|
| FastAPI | `8000` | Main API |
| PostgreSQL | `5432` | Persistence |
| Redis | `6379` | Caching |
| Prometheus | `9090` | Metrics |
| Grafana | `3000` | Dashboards |

### 3. Test the API

```bash
# Health check
curl http://localhost:8000/health

# Predict AAPL
curl -H "X-API-Key: your-api-key" \
     http://localhost:8000/predict/AAPL

# Force refresh
curl -H "X-API-Key: your-api-key" \
     "http://localhost:8000/predict/TSLA?force_refresh=true"

# POST request
curl -X POST http://localhost:8000/predict \
     -H "X-API-Key: your-api-key" \
     -H "Content-Type: application/json" \
     -d '{"ticker": "MSFT", "force_refresh": false}'
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health check |
| `GET` | `/predict/{ticker}` | Run prediction for ticker |
| `POST` | `/predict` | Run prediction (JSON body) |
| `GET` | `/analysis/{ticker}` | Fetch cached analysis |
| `GET` | `/history/{ticker}` | Paginated prediction history |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/docs` | Swagger UI (debug only) |

---

## 📊 Sample Response

```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "ticker": "AAPL",
  "company_name": "Apple Inc.",
  "current_price": 185.50,
  "direction": "bullish",
  "confidence_score": 0.74,
  "one_day_forecast": {
    "price_target": 187.20,
    "price_low": 184.50,
    "price_high": 189.00,
    "expected_return_pct": 0.92,
    "probability_up": 0.68
  },
  "one_week_forecast": { "..." : "..." },
  "one_month_forecast": { "..." : "..." },
  "risk": {
    "risk_level": "medium",
    "risk_score": 0.42,
    "warnings": ["Elevated VIX may increase short-term volatility"]
  },
  "investment_thesis": "## Executive Summary\nApple demonstrates...",
  "key_drivers": ["Strong EPS beat", "MACD bullish crossover", "Positive macro"],
  "processing_time_ms": 8423.5
}
```

---

## 🧪 Running Tests

```bash
# Install dev dependencies
pip install -r requirements.txt

# Run all tests with coverage
pytest tests/ -v --cov=app --cov-report=term-missing

# Run specific module
pytest tests/test_agents/test_technical_agent.py -v
```

---

## 📈 Prediction Weights

| Agent | Weight | Data Source |
|---|---|---|
| Technical Analysis | **35%** | Yahoo Finance (RSI, MACD, BB, SMA) |
| News Analysis | **25%** | NewsAPI.ai + GPT-4 |
| Sentiment | **15%** | LLM sentiment analysis |
| Fundamentals | **15%** | Yahoo Finance (P/E, EPS, ROE) |
| Macro | **10%** | Yahoo Finance (VIX, SPX, Yields) |

---

## 🔒 Security

- All endpoints protected by `X-API-Key` header
- Rate limiting: 20 req/min (predict), 60 req/min (analysis)
- Input sanitization on all ticker parameters
- Non-root Docker container
- No secrets in code — environment-only config

---

## 📦 Key Dependencies

| Package | Purpose |
|---|---|
| `langgraph` | Multi-agent orchestration |
| `langchain-openai` | LLM chains & prompts |
| `langsmith` | Tracing & observability |
| `yfinance` | Stock market data |
| `ta` | Technical indicators |
| `fastapi` | REST API framework |
| `sqlalchemy` | Async ORM |
| `redis` | Caching layer |
| `prometheus-client` | Metrics |
| `structlog` | Structured logging |
| `slowapi` | Rate limiting |
| `tenacity` | Retry logic |

---

## 🛠️ Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | ✅ | OpenAI GPT-4 API key |
| `NEWSAPI_KEY` | ✅ | NewsAPI.ai API key |
| `DATABASE_URL` | ✅ | PostgreSQL async connection URL |
| `REDIS_URL` | ✅ | Redis connection URL |
| `API_KEYS` | ✅ | JSON array of valid API keys |
| `LANGCHAIN_API_KEY` | ⚠️ | LangSmith tracing key (optional) |
| `OPENAI_MODEL` | ❌ | Default: `gpt-4-turbo-preview` |
| `DEBUG` | ❌ | Default: `false` |