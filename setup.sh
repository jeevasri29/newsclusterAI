#!/usr/bin/env bash
# ─────────────────────────────────────────────
# NewsCluster AI — One-Command Setup Script
# Usage: bash setup.sh
# ─────────────────────────────────────────────

set -e

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║     NewsCluster AI — Setup Script        ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# 1. Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
echo "⬇️  Installing dependencies..."
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
echo "✅ Dependencies installed"

# 3. Generate dataset
echo ""
echo "📰 Generating dataset..."
cd dataset
python create_dataset.py
cd ..

# 4. Train model
echo ""
echo "🧠 Training TF-IDF + KMeans model..."
cd model
python train_model.py
cd ..

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║  ✅ Setup complete! Starting Flask...    ║"
echo "╚══════════════════════════════════════════╝"
echo ""
echo "   Open: http://localhost:5000"
echo ""

# 5. Run Flask
python app.py
