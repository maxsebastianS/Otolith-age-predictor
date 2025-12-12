#!/bin/bash

cd "$(dirname "$0")"

# Check if venv exists, if not, create it
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    echo "Installing dependencies..."
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

# Run the main program
echo "Running Otolith Pipeline..."
python main.py