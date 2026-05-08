"""
AI Text Humanizer - Production Backend v4.0
Final version for Hivelocity deployment
Clean, optimized, production-ready
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from peft import PeftModel
import torch
import re
import os

# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(
    title="AI Text Humanizer API",
    description="Production API for AI text humanization",
    version="4.0.0"
)

# CORS - Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Frontend developer will configure
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# Global Variables
# ============================================================
model = None
tokenizer = None
device = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# Request/Response Models
# ============================================================
class HumanizeRequest(BaseModel):
    text: str
    style: str = "medium"

class HumanizeResponse(BaseModel):
    original_text: str
    humanized_text: str
    style: str
    words_processed: int
    note: str

# ============================================================
# Helper Functions
# ============================================================
def clean_output(text):
    """Remove placeholder tags from model output"""
    text = re.sub(r'\[BLANK\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[BLACK\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[BLUE BLANK\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[RED\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[FREEZE_\d+\]', '', text, flags=re.IGNORECASE)
    text = ' '.join(text.split())
    return text.strip()

# ============================================================
# Startup: Load Model
# ============================================================
@app.on_event("startup")
async def load_model():
    """Load model on server startup"""
    global model, tokenizer
    
    print("\n" + "="*60)
    print("🚀 AI TEXT HUMANIZER API - STARTING")
    print("="*60)
    
    # Model path - checks multiple locations
    model_path = os.getenv("MODEL_PATH")
    
    if not model_path:
        # Try common locations
        possible_paths = [
            r"C:\Users\hassa\ai-text-humanizer\models\text-humanizer-model",
            "./models/text-humanizer-model",
            "../models/text-humanizer-model",
            "/root/ai-text-humanizer/models/text-humanizer-model"  # Linux/server
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                model_path = path
                break
    
    print(f"📂 Model path: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("   Please set MODEL_PATH environment variable")
        return
    
    try:
        print("📝 Loading tokenizer...")
        print("   (First time: downloads ~50MB, one-time only)")
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2-large")
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        print("   ✓ Tokenizer loaded")
        
        print("🔄 Loading base model (GPT-2 Large)...")
        print("   (First time: downloads ~3GB, takes 5-15 min, one-time only)")
        print("   (Subsequent loads: instant from cache)")
        base_model = GPT2LMHeadModel.from_pretrained(
            "gpt2-large",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
        print("   ✓ Base model loaded")
        
        print("🔧 Loading LoRA adapters...")
        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.to(device)
        model.eval()
        print(f"   ✓ Model ready on {device}")
        
        print("\n" + "="*60)
        print("✅ API READY FOR REQUESTS")
        print("="*60)
        print(f"Device: {device}")
        print(f"Model: GPT-2 Large + LoRA")
        print(f"Max input: 250 words per request")
        print(f"Styles: light, medium, heavy")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n❌ ERROR loading model: {e}\n")
        model = None
        tokenizer = None

# ============================================================
# API Endpoints
# ============================================================

@app.get("/")
async def root():
    """Health check - API status"""
    return {
        "service": "AI Text Humanizer",
        "version": "4.0.0",
        "status": "healthy" if model is not None else "model_not_loaded",
        "model": "GPT-2 Large + LoRA",
        "model_loaded": model is not None,
        "device": device,
        "features": {
            "humanization": True,
            "styles": ["light", "medium", "heavy"],
            "max_words_per_request": 250
        },
        "endpoints": {
            "POST /humanize": "Humanize AI-generated text",
            "GET /styles": "Get available styles",
            "GET /health": "Detailed health check"
        }
    }

@app.post("/humanize", response_model=HumanizeResponse)
async def humanize_text(request: HumanizeRequest):
    """
    Main endpoint: Humanize AI-generated text
    
    Body:
    {
        "text": "Your AI-generated text here...",
        "style": "medium"  // Options: light, medium, heavy
    }
    """
    
    # Check model loaded
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Check server logs."
        )
    
    # Validate input
    if not request.text or len(request.text.strip()) < 10:
        raise HTTPException(
            status_code=400,
            detail="Text must be at least 10 characters"
        )
    
    # Check word limit
    word_count = len(request.text.split())
    if word_count > 250:
        raise HTTPException(
            status_code=400,
            detail=f"Text too long ({word_count} words). Maximum: 250 words per request. For longer texts, split into multiple requests or contact support for enterprise chunking."
        )
    
    # Validate style
    valid_styles = ["light", "medium", "heavy"]
    if request.style not in valid_styles:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid style. Options: {', '.join(valid_styles)}"
        )
    
    try:
        print(f"📝 Processing {word_count} words (style: {request.style})...")
        
        # Create prompt
        prompt = f"""### Instruction:
Rewrite the following AI-generated text to sound more natural and human-like.

### Input:
{request.text}

### Output:
"""
        
        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        # Temperature settings
        temperature_map = {
            "light": 0.6,    # Conservative
            "medium": 0.8,   # Balanced
            "heavy": 1.0     # Creative
        }
        temperature = temperature_map.get(request.style, 0.8)
        
        # Generate
        print("   ✨ Generating humanized text...")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=min(word_count * 2, 300),
                temperature=temperature,
                top_p=0.95,
                top_k=50,
                do_sample=True,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract output
        if "### Output:" in result:
            humanized = result.split("### Output:")[1].strip()
        else:
            humanized = result.strip()
        
        # Clean output
        humanized = clean_output(humanized)
        
        print(f"   ✅ Done! Output: {len(humanized.split())} words")
        
        return HumanizeResponse(
            original_text=request.text,
            humanized_text=humanized,
            style=request.style,
            words_processed=word_count,
            note="For AI detection testing, visit: gptzero.me or zerogpt.com"
        )
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Processing error: {str(e)}"
        )

@app.get("/styles")
async def get_styles():
    """Get available humanization styles"""
    return {
        "styles": [
            {
                "name": "light",
                "temperature": 0.6,
                "description": "Minimal changes, maintains formal tone",
                "best_for": "Academic papers, professional documents",
                "creativity": "Low"
            },
            {
                "name": "medium",
                "temperature": 0.8,
                "description": "Balanced natural flow (recommended)",
                "best_for": "Blog posts, articles, general content",
                "creativity": "Medium"
            },
            {
                "name": "heavy",
                "temperature": 1.0,
                "description": "Highly conversational and casual",
                "best_for": "Social media, casual blogs, creative writing",
                "creativity": "High"
            }
        ],
        "default": "medium",
        "note": "Choose style based on your content type and audience"
    }

@app.get("/health")
async def health():
    """Detailed health check"""
    
    # Model status
    model_status = {
        "loaded": model is not None,
        "type": "GPT-2 Large + LoRA",
        "parameters": "774M + 8M (LoRA)",
        "device": device
    }
    
    # System info
    if torch.cuda.is_available():
        system_info = {
            "gpu_available": True,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory": f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        }
    else:
        system_info = {
            "gpu_available": False,
            "cpu_mode": True
        }
    
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "version": "4.0.0",
        "model": model_status,
        "system": system_info,
        "uptime": "Check server metrics",
        "ready": model is not None
    }

# ============================================================
# Run Server
# ============================================================
if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("PORT", 8000))
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        log_level="info"
    )
