#!/bin/bash

# Shopify Demand Forecasting MVP - Startup Script
# This script helps you quickly start the complete system

set -e

echo "=================================================="
echo "🚀 Shopify Demand Forecasting MVP"
echo "=================================================="
echo ""

# Color codes
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Check Python
if ! command_exists python3; then
    echo -e "${RED}❌ Python 3 not found. Please install Python 3.8+${NC}"
    exit 1
fi

# Check virtual environment
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}⚠️  Virtual environment not found. Creating...${NC}"
    python3 -m venv venv
    echo -e "${GREEN}✅ Virtual environment created${NC}"
fi

# Activate virtual environment
echo -e "${BLUE}🔧 Activating virtual environment...${NC}"
source venv/bin/activate

# Check if dependencies are installed
if ! python -c "import fastapi" 2>/dev/null; then
    echo -e "${YELLOW}⚠️  Dependencies not installed. Installing...${NC}"
    pip install -r requirements_mvp.txt
    echo -e "${GREEN}✅ Dependencies installed${NC}"
fi

# Menu
echo ""
echo "Select an option:"
echo "1) Extract Data from Shopify"
echo "2) Train Ensemble Models"
echo "3) Start API Server Only"
echo "4) Start Dashboard Only"
echo "5) Start Complete System (API + Dashboard)"
echo "6) Run Full Pipeline (Extract → Train → Start)"
echo "7) Exit"
echo ""

read -p "Enter choice [1-7]: " choice

case $choice in
    1)
        echo -e "${BLUE}📡 Extracting data from Shopify...${NC}"
        python extract_shopify_data.py
        echo -e "${GREEN}✅ Data extraction complete!${NC}"
        ;;
    2)
        echo -e "${BLUE}🤖 Training ensemble models...${NC}"
        python train_ensemble.py
        echo -e "${GREEN}✅ Training complete!${NC}"
        ;;
    3)
        echo -e "${BLUE}🚀 Starting API server...${NC}"
        echo -e "${YELLOW}📝 API will be available at: http://localhost:8000${NC}"
        echo -e "${YELLOW}📝 API docs at: http://localhost:8000/docs${NC}"
        python api_server.py
        ;;
    4)
        echo -e "${BLUE}🎨 Starting Streamlit dashboard...${NC}"
        echo -e "${YELLOW}📝 Dashboard will be available at: http://localhost:8501${NC}"
        streamlit run streamlit_app_mvp.py
        ;;
    5)
        echo -e "${BLUE}🚀 Starting complete system...${NC}"
        echo -e "${YELLOW}📝 API: http://localhost:8000${NC}"
        echo -e "${YELLOW}📝 Dashboard: http://localhost:8501${NC}"
        echo ""
        echo -e "${GREEN}Press Ctrl+C to stop all services${NC}"
        echo ""

        # Start API in background
        python api_server.py &
        API_PID=$!

        # Wait a bit for API to start
        sleep 3

        # Start dashboard
        streamlit run streamlit_app_mvp.py &
        DASHBOARD_PID=$!

        # Wait for user interrupt
        trap "kill $API_PID $DASHBOARD_PID 2>/dev/null; exit" INT TERM

        echo -e "${GREEN}✅ Both services started!${NC}"
        wait
        ;;
    6)
        echo -e "${BLUE}🔄 Running full pipeline...${NC}"
        echo ""

        # Step 1: Extract data
        echo -e "${BLUE}Step 1/3: Extracting data from Shopify...${NC}"
        python extract_shopify_data.py

        if [ $? -eq 0 ]; then
            echo -e "${GREEN}✅ Data extraction complete${NC}"
            echo ""

            # Step 2: Train models
            echo -e "${BLUE}Step 2/3: Training ensemble models...${NC}"
            python train_ensemble.py

            if [ $? -eq 0 ]; then
                echo -e "${GREEN}✅ Training complete${NC}"
                echo ""

                # Step 3: Start system
                echo -e "${BLUE}Step 3/3: Starting system...${NC}"
                echo -e "${YELLOW}📝 API: http://localhost:8000${NC}"
                echo -e "${YELLOW}📝 Dashboard: http://localhost:8501${NC}"
                echo ""

                # Start API in background
                python api_server.py &
                API_PID=$!

                # Wait a bit
                sleep 3

                # Start dashboard
                streamlit run streamlit_app_mvp.py &
                DASHBOARD_PID=$!

                # Wait for user interrupt
                trap "kill $API_PID $DASHBOARD_PID 2>/dev/null; exit" INT TERM

                echo -e "${GREEN}✅ System ready!${NC}"
                wait
            else
                echo -e "${RED}❌ Training failed${NC}"
                exit 1
            fi
        else
            echo -e "${RED}❌ Data extraction failed${NC}"
            exit 1
        fi
        ;;
    7)
        echo -e "${BLUE}👋 Goodbye!${NC}"
        exit 0
        ;;
    *)
        echo -e "${RED}❌ Invalid choice${NC}"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}Done!${NC}"
