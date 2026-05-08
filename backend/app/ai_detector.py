"""
AI Detection Checker
Checks how "AI-like" text appears using multiple heuristics
"""

import re
from collections import Counter
import math

class AIDetector:
    """
    Simple AI detection based on linguistic patterns
    (This is a basic version - in production, you'd use GPTZero API or similar)
    """
    
    def __init__(self):
        # Common AI writing patterns
        self.ai_phrases = [
            "it is important to note",
            "it's worth noting",
            "in conclusion",
            "furthermore",
            "moreover",
            "additionally",
            "consequently",
            "subsequently",
            "in summary",
            "to summarize",
            "in other words",
            "that being said",
            "it goes without saying",
            "needless to say",
            "as a matter of fact",
            "delve into",
            "realm of",
            "landscape of",
            "tapestry of",
            "myriad of"
        ]
        
    def calculate_perplexity_proxy(self, text):
        """
        Simple perplexity proxy based on word repetition
        Lower = more predictable = more AI-like
        """
        words = text.lower().split()
        if len(words) < 10:
            return 50.0
        
        word_counts = Counter(words)
        unique_ratio = len(word_counts) / len(words)
        
        # AI text tends to have higher unique word ratio
        # This is inverted for scoring
        perplexity_score = unique_ratio * 100
        
        return min(perplexity_score, 100)
    
    def calculate_burstiness(self, text):
        """
        Burstiness: Variation in sentence length
        Higher = more human (humans vary sentence length more)
        """
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) < 3:
            return 30.0
        
        lengths = [len(s.split()) for s in sentences]
        
        if len(lengths) < 2:
            return 30.0
        
        # Calculate standard deviation
        mean_length = sum(lengths) / len(lengths)
        variance = sum((x - mean_length) ** 2 for x in lengths) / len(lengths)
        std_dev = math.sqrt(variance)
        
        # Normalize to 0-100 scale
        burstiness_score = min((std_dev / mean_length) * 100, 100)
        
        return burstiness_score
    
    def check_ai_phrases(self, text):
        """
        Check for common AI phrases
        """
        text_lower = text.lower()
        found_phrases = 0
        
        for phrase in self.ai_phrases:
            if phrase in text_lower:
                found_phrases += 1
        
        # More phrases = more AI-like
        phrase_score = min(found_phrases * 10, 100)
        
        return phrase_score
    
    def calculate_repetition(self, text):
        """
        Check for repetitive patterns (AI tends to repeat structures)
        """
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip().lower() for s in sentences if s.strip()]
        
        if len(sentences) < 3:
            return 20.0
        
        # Check sentence starters
        starters = [s.split()[0] if s.split() else '' for s in sentences]
        starter_counts = Counter(starters)
        
        # High repetition of starters = more AI-like
        max_repetition = max(starter_counts.values()) if starter_counts else 1
        repetition_ratio = max_repetition / len(sentences)
        
        repetition_score = min(repetition_ratio * 100, 100)
        
        return repetition_score
    
    def detect(self, text):
        """
        Main detection function
        Returns AI probability (0-100%)
        """
        if not text or len(text.strip()) < 50:
            return {
                "ai_probability": 0,
                "confidence": "low",
                "details": "Text too short to analyze"
            }
        
        # Calculate individual scores
        perplexity = self.calculate_perplexity_proxy(text)
        burstiness = self.calculate_burstiness(text)
        phrase_score = self.check_ai_phrases(text)
        repetition = self.calculate_repetition(text)
        
        # Weighted combination
        # Lower perplexity = more AI
        # Lower burstiness = more AI
        # Higher phrase score = more AI
        # Higher repetition = more AI
        
        ai_score = (
            (100 - perplexity) * 0.25 +  # Inverted
            (100 - burstiness) * 0.30 +  # Inverted
            phrase_score * 0.25 +
            repetition * 0.20
        )
        
        ai_probability = min(max(ai_score, 0), 100)
        
        # Determine confidence
        if ai_probability < 30:
            confidence = "high"
            label = "Likely Human"
        elif ai_probability < 60:
            confidence = "medium"
            label = "Mixed/Uncertain"
        else:
            confidence = "high"
            label = "Likely AI"
        
        return {
            "ai_probability": round(ai_probability, 1),
            "confidence": confidence,
            "label": label,
            "details": {
                "perplexity_score": round(perplexity, 1),
                "burstiness_score": round(burstiness, 1),
                "ai_phrases_found": round(phrase_score / 10, 0),
                "repetition_score": round(repetition, 1)
            }
        }
    
    def compare_before_after(self, original_text, humanized_text):
        """
        Compare AI scores before and after humanization
        """
        before = self.detect(original_text)
        after = self.detect(humanized_text)
        
        improvement = before["ai_probability"] - after["ai_probability"]
        improvement_percent = (improvement / before["ai_probability"] * 100) if before["ai_probability"] > 0 else 0
        
        return {
            "before": before,
            "after": after,
            "improvement": {
                "absolute": round(improvement, 1),
                "percentage": round(improvement_percent, 1),
                "status": "improved" if improvement > 0 else "no_change"
            }
        }


# Example usage
if __name__ == "__main__":
    detector = AIDetector()
    
    # Test with AI-generated text
    ai_text = """
    It is important to note that artificial intelligence is transforming the landscape 
    of modern technology. Furthermore, machine learning algorithms are being implemented 
    across various industries. Moreover, this technological advancement presents both 
    opportunities and challenges. In conclusion, the future of AI remains promising.
    """
    
    result = detector.detect(ai_text)
    print("AI Detection Result:")
    print(f"AI Probability: {result['ai_probability']}%")
    print(f"Label: {result['label']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Details: {result['details']}")
