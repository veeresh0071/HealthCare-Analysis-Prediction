#!/usr/bin/env python
"""
Complete startup script for Healthcare ML Prediction API
Steps:
1. Train the model (if not already trained)
2. Start the FastAPI server
"""

import subprocess
import sys
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

def train_model():
    """Train the ML model"""
    print("=" * 50)
    print("STEP 1: Training Model...")
    print("=" * 50)
    try:
        result = subprocess.run([sys.executable, str(BASE_DIR / "train_model.py")], check=True)
        print("✓ Model training completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error during model training: {e}")
        return False

def start_server():
    """Start the FastAPI server"""
    print("\n" + "=" * 50)
    print("STEP 2: Starting FastAPI Server...")
    print("=" * 50)
    print("Server running at: http://127.0.0.1:8000")
    print("API Docs at: http://127.0.0.1:8000/docs")
    print("Press Ctrl+C to stop the server\n")
    try:
        subprocess.run(
            [sys.executable, "-m", "uvicorn", "main:app", "--reload"],
            cwd=BASE_DIR,
            check=True
        )
    except KeyboardInterrupt:
        print("\nServer stopped.")
    except subprocess.CalledProcessError as e:
        print(f"✗ Error starting server: {e}")

if __name__ == "__main__":
    # Check if model exists
    model_path = BASE_DIR / "models" / "healthcare_model.pkl"
    
    if not model_path.exists():
        print("Model not found. Training model first...\n")
        if not train_model():
            print("Failed to train model. Exiting.")
            sys.exit(1)
    else:
        print("Model found. Skipping training...\n")
    
    # Start server
    start_server()
