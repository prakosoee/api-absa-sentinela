# API ABSA Sentinela

API untuk labeling data menggunakan ABSA (Aspect-Based Sentiment Analysis) dengan FastAPI dan fine-tuned IndoBERT model.

## Features

- 🚀 **Fast API** dengan FastAPI framework
- 🤖 **Fine-tuned IndoBERT** untuk analisis sentiment F&B Indonesia
- 📊 **3 Aspects**: food_quality, service, price
- 💯 **Multi-label Classification** untuk setiap aspect
- 📈 **Trend Analysis** dengan daily sentiment aggregation
- ⚡ **Optimized** - Model di-load sekali saja saat startup

## Installation

```bash
# Clone repository
cd d:\coding\python\api-absa-sentinela

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Start Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### API Documentation

Buka browser: `http://localhost:8000/docs`

### Example Request

```bash
curl -X POST "http://localhost:8000/api/v1/absa" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@example-data-test/datatest.json"
```

### Example Response

```json
{
  "status": "success",
  "message": "ABSA analysis completed successfully",
  "data": {
    "summary": {
      "distribution": {
        "food_quality": { "positive": 12, "negative": 3, "neutral": 272 },
        "service": { "positive": 98, "negative": 21, "neutral": 168 },
        "price": { "positive": 15, "negative": 7, "neutral": 265 }
      },
      "percentage": {
        "food_quality": {
          "positive": 4.18,
          "negative": 1.04,
          "neutral": 94.78
        },
        "service": { "positive": 34.15, "negative": 7.31, "neutral": 58.54 },
        "price": { "positive": 5.23, "negative": 2.44, "neutral": 92.33 }
      },
      "overall_sentiment": { "positive": 104, "negative": 28, "neutral": 155 }
    },
    "relevance_analysis": {
      "relevant_comments": 113,
      "non_relevant_comments": 174,
      "relevant_ratio_percent": 39.37
    },
    "top_comments": {
      "service": {
        "positive": ["Edukasinya sangat membantu..."],
        "negative": ["Admin kurang responsif..."]
      }
    },
    "sentiment_trend": {
      "granularity": "daily",
      "trend": [
        { "date": "2025-11-18", "positive": 45, "negative": 12, "neutral": 88 }
      ]
    }
  }
}
```

## Project Structure

```
api-absa-sentinela/
├── app/
│   ├── api/v1/endpoints/     # API endpoints
│   ├── core/                 # Configuration
│   ├── models/               # Pydantic schemas & custom models
│   ├── services/             # Business logic
│   └── utils/                # Utilities
├── absa-fnb-model/           # Fine-tuned model
├── example-data-test/        # Test data
└── requirements.txt
```

## Model Information

- **Base Model**: IndoBERT
- **Architecture**: BertForMultiLabelClassification
- **Aspects**: food_quality, service, price
- **Labels per Aspect**: negative (0), neutral (1), positive (2)
- **Model Size**: ~497MB

## API Endpoints

### POST /api/v1/absa

Upload JSON file dengan struktur Instagram posts + comments.

**Request**:

- File upload (multipart/form-data)
- Max size: 2MB

**Response**: JSON dengan distribusi sentiment, top comments, dan trend analysis
