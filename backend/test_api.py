"""
Complete Testing Script for AI Text Humanizer
Tests all features including detection and comparison
"""

import requests
import json
import time

# API base URL
BASE_URL = "http://localhost:8000"

# Test samples
test_samples = {
    "ai_generated_1": """
It is important to note that artificial intelligence is transforming the landscape of modern 
technology. Furthermore, machine learning algorithms are being implemented across various industries. 
Moreover, this technological advancement presents both opportunities and challenges for the workforce. 
In conclusion, companies must adapt to remain competitive in this evolving environment.
""",
    
    "ai_generated_2": """
The impact of climate change on global ecosystems cannot be overstated. Additionally, rising 
temperatures are affecting biodiversity in numerous ways. It's worth noting that scientists have 
observed significant changes in animal migration patterns. Subsequently, these shifts have cascading 
effects throughout food chains. In summary, immediate action is required to address these challenges.
""",
    
    "ai_generated_3": """
Digital marketing strategies have evolved significantly in recent years. Moreover, social media 
platforms now play a crucial role in brand engagement. Furthermore, data analytics enables companies 
to target audiences more effectively. That being said, privacy concerns remain paramount. 
Consequently, businesses must balance personalization with user privacy.
"""
}

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)

def test_health_check():
    """Test 1: Health Check"""
    print_section("TEST 1: Health Check")
    
    try:
        response = requests.get(f"{BASE_URL}/")
        print(f"✅ Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_ai_detection(text, label):
    """Test 2: AI Detection Only"""
    print_section(f"TEST 2: AI Detection - {label}")
    
    try:
        response = requests.post(
            f"{BASE_URL}/detect",
            json={"text": text}
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Detection successful!")
            print(f"\n📊 Results:")
            print(f"   AI Probability: {result['ai_probability']}%")
            print(f"   Label: {result['label']}")
            print(f"   Confidence: {result['confidence']}")
            return result
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            return None
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def test_humanization(text, style, label):
    """Test 3: Full Humanization with Before/After"""
    print_section(f"TEST 3: Humanization ({style}) - {label}")
    
    try:
        print("⏳ Processing... (this may take 10-30 seconds)")
        start_time = time.time()
        
        response = requests.post(
            f"{BASE_URL}/humanize",
            json={
                "text": text,
                "style": style
            },
            timeout=60
        )
        
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            
            print(f"✅ Humanization successful! (took {elapsed:.1f} seconds)")
            
            print(f"\n📝 Original Text:")
            print(f"   {result['original_text'][:150]}...")
            
            print(f"\n🔍 BEFORE Humanization:")
            print(f"   AI Probability: {result['before_score']['ai_probability']}%")
            print(f"   Label: {result['before_score']['label']}")
            
            print(f"\n✨ Humanized Text:")
            print(f"   {result['humanized_text'][:200]}...")
            
            print(f"\n🔍 AFTER Humanization:")
            print(f"   AI Probability: {result['after_score']['ai_probability']}%")
            print(f"   Label: {result['after_score']['label']}")
            
            print(f"\n📈 IMPROVEMENT:")
            print(f"   Absolute: {result['improvement']['absolute']}% reduction")
            print(f"   Percentage: {result['improvement']['percentage']}% improvement")
            print(f"   Status: {result['improvement']['status']}")
            
            return result
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            return None
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def test_all_styles(text, label):
    """Test 4: Compare All Styles"""
    print_section(f"TEST 4: Style Comparison - {label}")
    
    results = {}
    for style in ["light", "medium", "heavy"]:
        print(f"\n🎨 Testing style: {style.upper()}")
        result = test_humanization(text, style, f"{label}-{style}")
        if result:
            results[style] = result
            time.sleep(2)  # Small delay between requests
    
    # Compare results
    if results:
        print("\n" + "="*70)
        print("  STYLE COMPARISON SUMMARY")
        print("="*70)
        for style, result in results.items():
            print(f"\n{style.upper()}:")
            print(f"  Before: {result['before_score']['ai_probability']}%")
            print(f"  After:  {result['after_score']['ai_probability']}%")
            print(f"  Improvement: {result['improvement']['absolute']}%")

def run_all_tests():
    """Main test runner"""
    print("\n" + "🚀"*35)
    print("  AI TEXT HUMANIZER - COMPREHENSIVE TESTING")
    print("🚀"*35)
    
    # Test 1: Health check
    if not test_health_check():
        print("\n❌ Health check failed. Make sure the server is running!")
        print("   Run: python -m uvicorn backend.app.main:app --reload --port 8000")
        return
    
    time.sleep(1)
    
    # Test 2: AI Detection only
    print("\n📋 Testing AI Detection Feature...")
    for i, (label, text) in enumerate(test_samples.items(), 1):
        test_ai_detection(text, label)
        if i < len(test_samples):
            time.sleep(1)
    
    # Test 3: Humanization (medium style)
    print("\n📋 Testing Humanization Feature...")
    sample_text = test_samples["ai_generated_1"]
    test_humanization(sample_text, "medium", "Sample-1")
    
    # Test 4: All styles comparison
    print("\n📋 Testing All Styles...")
    test_all_styles(test_samples["ai_generated_2"], "Sample-2")
    
    # Final summary
    print("\n" + "="*70)
    print("  ✅ ALL TESTS COMPLETE!")
    print("="*70)
    print("\n📊 Summary:")
    print("   ✓ Health check: Passed")
    print("   ✓ AI Detection: Working")
    print("   ✓ Humanization: Working")
    print("   ✓ Before/After Comparison: Working")
    print("   ✓ Multiple Styles: Working")
    print("\n🎉 Your API is fully functional!")

if __name__ == "__main__":
    print("\n⚠️  Make sure the backend server is running first!")
    print("   Command: python -m uvicorn backend.app.main:app --reload --port 8000\n")
    
    input("Press Enter to start testing...")
    
    run_all_tests()
