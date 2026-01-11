"""
llm_utils.py - LLM providers for financial analysis

Supported providers:
- Groq (cloud, fast): llama-3.1-8b-instant
- HF Local: Custom Llama endpoint
- FinGPT: Domain-specific financial model
"""

import os
import json
import logging
from dataclasses import dataclass
from typing import Optional, Dict, Any

import requests

# Load environment
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE_DIR, "api_key.env")
if os.path.exists(ENV_PATH):
    load_dotenv(ENV_PATH)

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Standard LLM response wrapper."""
    text: str
    error: Optional[str] = None
    
    @property
    def is_valid(self) -> bool:
        return self.error is None and bool(self.text.strip())


# ============================================================================
# Groq LLM (Cloud-based, fast, reliable)
# ============================================================================

class GroqLLM:
    """Groq LLM client - no proxies argument, clean initialization."""
    
    def __init__(self, model: str = "llama-3.1-8b-instant"):
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY not set in api_key.env or environment. "
                "Get one at https://console.groq.com/"
            )
        
        # Import here to avoid dependency issues
        try:
            from groq import Groq
        except ImportError:
            raise RuntimeError(
                "groq package not installed. Run: pip install --upgrade groq"
            )
        
        # Initialize Groq client with ONLY api_key argument
        # No proxies, no client_options, no extra kwargs
        self.client = Groq(api_key=api_key)
        self.model = model
        logger.info(f"✓ Groq client initialized with model: {model}")

    def generate(self, prompt: str, max_tokens: int = 512) -> LLMResponse:
        """Generate text using Groq."""
        try:
            chat = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a financial analysis assistant. "
                            "Be concise, numeric where possible, and avoid speculation."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=0.2,
            )
            text = chat.choices[0].message.content.strip()
            return LLMResponse(text=text)
        except Exception as e:
            logger.error(f"Groq generation failed: {e}")
            return LLMResponse(text="", error=str(e))


# ============================================================================
# Hugging Face Local Endpoint (Custom hosted model)
# ============================================================================

class HFLlamaLocal:
    """Hugging Face local/custom endpoint for Llama models."""
    
    def __init__(self):
        self.endpoint = os.getenv("HF_LOCAL_ENDPOINT", "").strip()
        if not self.endpoint:
            raise RuntimeError(
                "HF_LOCAL_ENDPOINT not set. Provide a Hugging Face inference endpoint URL."
            )
        self.token = os.getenv("HF_TOKEN", "").strip()
        logger.info(f"✓ HF Local endpoint initialized: {self.endpoint[:50]}...")

    def generate(self, prompt: str, max_tokens: int = 512) -> LLMResponse:
        """Generate text via HF endpoint."""
        try:
            headers = {}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
            
            payload = {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": max_tokens,
                    "temperature": 0.2,
                    "do_sample": False,
                },
            }
            
            resp = requests.post(
                self.endpoint,
                json=payload,
                headers=headers,
                timeout=60,
            )
            resp.raise_for_status()
            
            data = resp.json()
            if isinstance(data, list) and data and "generated_text" in data[0]:
                text = data[0]["generated_text"]
            else:
                text = str(data)
            
            return LLMResponse(text=text.strip())
        except Exception as e:
            logger.error(f"HF Local generation failed: {e}")
            return LLMResponse(text="", error=str(e))


# ============================================================================
# FinGPT Local (Financial domain-specific, GPU-optimized)
# ============================================================================

class HFFinGPTLocal:
    """FinGPT model loaded locally (requires GPU or significant CPU)."""
    
    def __init__(self, model_name: Optional[str] = None):
        if model_name is None:
            # Default to a lightweight FinGPT variant
            model_name = os.getenv(
                "FINGPT_MODEL_NAME",
                "FinGPT/fingpt-mt_chatglm2-6b_lora"
            )
        
        self.model_name = model_name
        logger.info(f"Loading FinGPT model: {model_name}...")
        
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
        except ImportError:
            raise RuntimeError(
                "transformers or torch not installed. "
                "Run: pip install --upgrade transformers torch"
            )
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=(
                    torch.float16 if torch.cuda.is_available() else torch.float32
                ),
                device_map="auto",
            )
            logger.info(f"✓ FinGPT model loaded on device: {self.model.device}")
        except Exception as e:
            logger.error(f"Failed to load FinGPT model {model_name}: {e}")
            raise

    def generate(self, prompt: str, max_tokens: int = 512) -> LLMResponse:
        """Generate text using FinGPT locally."""
        try:
            import torch
            
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=0.2,
                    do_sample=False,
                )
            
            text = self.tokenizer.decode(output[0], skip_special_tokens=True)
            if text.startswith(prompt):
                text = text[len(prompt):].strip()
            
            return LLMResponse(text=text)
        except Exception as e:
            logger.error(f"FinGPT generation failed: {e}")
            return LLMResponse(text="", error=str(e))


# ============================================================================
# FinGPT Analyzer (Main orchestrator for financial analysis)
# ============================================================================

class FinGPTAnalyzer:
    """High-level financial analysis orchestrator."""
    
    def __init__(self, llm):
        self.llm = llm

    def generate_summary(self, text: str) -> str:
        """Generate executive summary of annual report."""
        prompt = (
            "You are a FinGPT-style financial language model. "
            "Provide an executive summary of the following annual report. "
            "Highlight business overview, key segments, major events, risk factors, "
            "and overall financial performance. Use 8–12 bullet points.\n\n"
            f"REPORT TEXT:\n{text[:15000]}"
        )
        response = self.llm.generate(prompt, max_tokens=900)
        return response.text if response.is_valid else "Summary generation failed."

    def extract_financial_metrics(self, text: str) -> Dict[str, Any]:
        """Extract KPIs as structured JSON."""
        prompt = (
            "From the annual report text below, extract key financial KPIs as a JSON object. "
            "Fields: Revenue, NetIncome, OperatingIncome, EPS, TotalAssets, TotalLiabilities, "
            "Equity, ROE, ROA, ProfitMargin. Use numeric values where available, otherwise null. "
            "Return ONLY valid JSON, no markdown, no explanation.\n\n"
            f"REPORT TEXT:\n{text[:15000]}"
        )
        response = self.llm.generate(prompt, max_tokens=800)
        
        if not response.is_valid:
            return self._default_metrics()
        
        try:
            # Clean response: remove markdown code blocks if present
            raw = response.text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            
            data = json.loads(raw)
            if not isinstance(data, dict):
                return self._default_metrics()
            return data
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse JSON metrics: {response.text[:200]}")
            return self._default_metrics()

    def extract_financial_tables(self, text: str) -> Dict[str, Any]:
        """Extract financial tables as structured JSON."""
        prompt = (
            "From the annual report text below, identify key financial tables and "
            "convert them into structured JSON. Focus on:\n"
            "- Income statement (Total Income, Total Expenditure, Profit before tax, "
            "Profit after tax, EPS)\n"
            "- Balance sheet (Total Assets, Total Liabilities, Equity)\n"
            "- Segment revenue and operating margin by segment\n"
            "- Revenue by geography\n\n"
            "Return a JSON object with keys: 'income_statement', 'balance_sheet', "
            "'segment_breakdown', and 'geography_breakdown'. "
            "Each should be a list of dicts with: 'metric', 'value', 'period'/'category'. "
            "Return ONLY valid JSON.\n\n"
            f"REPORT TEXT:\n{text[:15000]}"
        )
        response = self.llm.generate(prompt, max_tokens=1200)
        
        if not response.is_valid:
            return {}
        
        try:
            raw = response.text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            
            data = json.loads(raw)
            if not isinstance(data, dict):
                return {}
            return data
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse JSON tables: {response.text[:200]}")
            return {}

    def interpret_performance(self, metrics: Dict[str, Any]) -> str:
        """Narrative interpretation of financial metrics."""
        prompt = (
            "You are a financial analyst. Based on the structured KPI data below, "
            "write a concise narrative (6–10 bullet points) describing performance. "
            "Mention:\n"
            "- Whether revenue and profit improved or declined.\n"
            "- Profitability (margins) and any weakness/strength.\n"
            "- Balance sheet strength: leverage (liabilities vs assets/equity).\n"
            "- Any key risks or concerns implied by the numbers.\n\n"
            f"KPI DATA (JSON):\n{json.dumps(metrics, indent=2)}\n\n"
            "Write the answer for a general investor audience."
        )
        response = self.llm.generate(prompt, max_tokens=500)
        return response.text if response.is_valid else "Performance interpretation failed."

    def analyze_financial_report(self, text: str) -> str:
        """High-level financial analysis and insights."""
        prompt = (
            "You are a financial analyst. Provide high-level insights about this report: "
            "trends in revenue, profitability, leverage, and major risks.\n\n"
            f"{text[:5000]}"
        )
        response = self.llm.generate(prompt, max_tokens=600)
        return response.text if response.is_valid else "Analysis failed."

    @staticmethod
    def _default_metrics() -> Dict[str, Any]:
        """Default empty metrics dictionary."""
        return {
            "Revenue": None,
            "NetIncome": None,
            "OperatingIncome": None,
            "EPS": None,
            "TotalAssets": None,
            "TotalLiabilities": None,
            "Equity": None,
            "ROE": None,
            "ROA": None,
            "ProfitMargin": None,
        }


# ============================================================================
# Factory function for analyzer instantiation
# ============================================================================

def get_fingpt_analyzer(provider: str) -> FinGPTAnalyzer:
    """
    Factory function to create analyzer with specified LLM provider.
    
    Args:
        provider: "groq", "huggingface", or "fingpt"
    
    Returns:
        FinGPTAnalyzer instance
    
    Raises:
        ValueError: If provider not supported
        RuntimeError: If LLM initialization fails
    """
    provider = provider.lower().strip()
    
    if provider == "groq":
        logger.info("Initializing Groq analyzer...")
        llm = GroqLLM()
    elif provider == "huggingface":
        logger.info("Initializing HF Local analyzer...")
        llm = HFLlamaLocal()
    elif provider == "fingpt":
        logger.info("Initializing FinGPT analyzer...")
        llm = HFFinGPTLocal()
    else:
        raise ValueError(
            f"Unsupported provider: {provider}. "
            "Choose from: groq, huggingface, fingpt"
        )
    
    return FinGPTAnalyzer(llm)


# ============================================================================
# Health check and diagnostic utilities
# ============================================================================

def check_llm_availability() -> Dict[str, bool]:
    """Check which LLM providers are available."""
    status = {}
    
    # Check Groq
    try:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        status["groq"] = bool(api_key)
    except:
        status["groq"] = False
    
    # Check HF Local
    try:
        endpoint = os.getenv("HF_LOCAL_ENDPOINT", "").strip()
        status["huggingface"] = bool(endpoint)
    except:
        status["huggingface"] = False
    
    # Check FinGPT (requires transformers)
    try:
        import torch
        status["fingpt"] = True
    except:
        status["fingpt"] = False
    
    return status


if __name__ == "__main__":
    # Quick diagnostic
    print("LLM Provider Availability:")
    for provider, available in check_llm_availability().items():
        status = "✓ Available" if available else "✗ Not configured"
        print(f"  {provider}: {status}")