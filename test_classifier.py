#!/usr/bin/env python3
"""
Test script for PlantClassifier functionality.
"""

import torch
import numpy as np
from models.plant_classifier import PlantClassifier
from models.feature_extractor import PlantFeatureExtractor
from PIL import Image
import os

def test_model_initialization():
    """Test model initialization."""
    print("Testing model initialization...")
    try:
        classifier = PlantClassifier(num_classes=30)
        print("✓ Model initialized successfully")
        print(f"  - Device: {classifier.device}")
        print(f"  - Model type: {type(classifier.model)}")
        print(f"  - Number of classes: {classifier.num_classes}")
        return classifier
    except Exception as e:
        print(f"✗ Model initialization failed: {e}")
        return None

def test_feature_extraction():
    """Test feature extraction."""
    print("\nTesting feature extraction...")
    try:
        extractor = PlantFeatureExtractor()
        print("✓ Feature extractor initialized")

        # Create a dummy image (224x224 RGB)
        dummy_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        features = extractor.extract_features(dummy_image)
        print("✓ Feature extraction successful")
        print(f"  - Feature shape: {features.shape}")
        print(f"  - Feature type: {type(features)}")
        return features
    except Exception as e:
        print(f"✗ Feature extraction failed: {e}")
        return None

def test_prediction(classifier, features):
    """Test prediction functionality."""
    print("\nTesting prediction...")
    try:
        if features is None:
            print("✗ No features available for prediction")
            return False

        result = classifier.predict(features)
        print("✓ Prediction successful")
        print(f"  - Top prediction: {result['top_prediction']}")
        print(f"  - Confidence: {result['confidence']:.4f}")
        print(f"  - Top 5 results: {len(result['top5'])}")
        return True
    except Exception as e:
        print(f"✗ Prediction failed: {e}")
        return False

def test_training_compatibility(classifier):
    """Test training loop compatibility."""
    print("\nTesting training compatibility...")
    try:
        # Create dummy feature data (2048-dim features)
        batch_size = 4
        dummy_features = torch.randn(batch_size, 2048).to(classifier.device)
        dummy_labels = torch.randint(0, classifier.num_classes, (batch_size,)).to(classifier.device)

        classifier.model.train()
        optimizer = torch.optim.Adam(classifier.model.parameters(), lr=0.001)
        criterion = torch.nn.CrossEntropyLoss()

        optimizer.zero_grad()
        outputs = classifier.model(dummy_features)
        loss = criterion(outputs, dummy_labels)
        loss.backward()
        optimizer.step()

        print("✓ Training step successful")
        print(f"  - Loss: {loss.item():.4f}")
        return True
    except Exception as e:
        print(f"✗ Training compatibility failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Starting PlantClassifier Tests\n")

    # Test 1: Model initialization
    classifier = test_model_initialization()
    if not classifier:
        return

    # Test 2: Feature extraction
    features = test_feature_extraction()

    # Test 3: Prediction
    prediction_success = test_prediction(classifier, features)

    # Test 4: Training compatibility
    training_success = test_training_compatibility(classifier)

    # Summary
    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    print(f"Model Initialization: {'✓ PASS' if classifier else '✗ FAIL'}")
    print(f"Feature Extraction: {'✓ PASS' if features is not None else '✗ FAIL'}")
    print(f"Prediction: {'✓ PASS' if prediction_success else '✗ FAIL'}")
    print(f"Training Compatibility: {'✓ PASS' if training_success else '✗ FAIL'}")

    all_pass = classifier and features is not None and prediction_success and training_success
    print(f"\nOverall: {'🎉 ALL TESTS PASSED' if all_pass else '❌ SOME TESTS FAILED'}")

if __name__ == "__main__":
    main()
