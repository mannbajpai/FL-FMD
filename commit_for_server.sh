#!/bin/bash
# Quick commit script for GPU server setup

echo "📝 Preparing code for GPU server deployment..."
echo ""

# Check git status
echo "Current branch:"
git branch --show-current

echo ""
echo "Modified files:"
git status --short

echo ""
read -p "Commit message (or press Enter for default): " commit_msg

if [ -z "$commit_msg" ]; then
    commit_msg="Add GPU server setup guide and improved evidence generation script"
fi

echo ""
echo "📦 Staging files..."
git add src/*.py
git add config/*.json
git add generate_mocheg_evidence.py
git add requirements.txt
git add README.md
git add RESEARCH_DOCUMENTATION.md
git add ROADMAP_TO_84_PERCENT.md
git add OLLAMA_PERFORMANCE_ANALYSIS.md
git add GPU_SERVER_SETUP_GUIDE.md
git add CLEANUP_PLAN.md
git add FILES_MANIFEST.md
git add EXPERIMENTS.md

echo "✅ Files staged"
echo ""

echo "🔍 Staged changes:"
git status --short

echo ""
read -p "Proceed with commit? (y/n): " proceed

if [ "$proceed" = "y" ] || [ "$proceed" = "Y" ]; then
    echo ""
    echo "💾 Committing..."
    git commit -m "$commit_msg"
    
    echo ""
    echo "🚀 Pushing to GitHub..."
    git push origin main
    
    echo ""
    echo "✅ Done! Code pushed to mannbajpai/FL-FMD"
    echo ""
    echo "📋 Next steps:"
    echo "1. Prepare dataset for transfer (see GPU_SERVER_SETUP_GUIDE.md)"
    echo "2. Connect to GPU server via AnyDesk"
    echo "3. Follow Phase 2 & 3 in GPU_SERVER_SETUP_GUIDE.md"
else
    echo "❌ Commit cancelled"
fi
