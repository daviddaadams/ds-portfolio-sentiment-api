#!/bin/bash
# Script to run tests with coverage

echo "🧪 Running test suite..."

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Run tests with coverage
pytest tests/ -v --cov=src --cov-report=html --cov-report=term

echo ""
echo "✅ Tests completed!"
echo "📊 Coverage report generated: htmlcov/index.html"
echo ""
echo "To view the coverage report, run:"
echo "  open htmlcov/index.html    (macOS)"
echo "  xdg-open htmlcov/index.html (Linux)"
