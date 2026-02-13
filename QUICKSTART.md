# 🚀 Quick Start Guide

Get the Sentiment Analysis API running in under 5 minutes!

## Option 1: Docker (Easiest)

```bash
# Start the API
docker-compose up -d

# Check it's running
curl http://localhost:8000/health

# View logs
docker-compose logs -f

# Stop when done
docker-compose down
```

**API is now live at http://localhost:8000** 🎉

---

## Option 2: Local Installation

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)

### Setup Steps

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd sentiment-api

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the API
uvicorn src.api:app --reload

# Or use the helper script
./run_api.sh
```

**API is now live at http://localhost:8000** 🎉

---

## First API Call

### Test in browser
Visit: http://localhost:8000/docs

### Test with cURL
```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is amazing!"}'
```

### Test with Python
```python
import requests

response = requests.post(
    "http://localhost:8000/analyze",
    json={"text": "I love this product!"}
)

print(response.json())
```

**Expected Output:**
```json
{
  "text": "I love this product!",
  "result": {
    "sentiment": "positive",
    "confidence": 0.9995,
    "label": 1,
    "scores": {
      "negative": 0.0005,
      "positive": 0.9995
    }
  },
  "processing_time_ms": 45.23
}
```

---

## Run Tests

```bash
# Simple test run
pytest tests/

# With coverage report
./run_tests.sh

# View coverage
open htmlcov/index.html
```

---

## Explore Data

```bash
# Install Jupyter
pip install jupyter

# Run the analysis notebook
jupyter notebook notebooks/exploration.ipynb
```

---

## Next Steps

1. ✅ Read [README.md](README.md) for full API documentation
2. 📚 Study [LEARN.md](LEARN.md) to understand the concepts
3. 🔧 Modify the code and experiment
4. 🚀 Deploy to production!

---

## Troubleshooting

### Model download fails
The first run downloads the DistilBERT model (~255MB). Ensure you have:
- Stable internet connection
- Sufficient disk space
- No firewall blocking HuggingFace

### Port 8000 already in use
```bash
# Use a different port
uvicorn src.api:app --port 8080

# Or find and kill the process using 8000
lsof -ti:8000 | xargs kill -9
```

### Import errors
```bash
# Ensure you're in the virtual environment
source venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt
```

---

## Need Help?

- 📖 Full docs: [README.md](README.md)
- 🎓 Learning guide: [LEARN.md](LEARN.md)
- 🐛 Issues: [GitHub Issues](https://github.com/yourusername/sentiment-api/issues)

---

**Happy analyzing! 🎭**
