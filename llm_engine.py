from google import genai
from typing import List

class LLMEngine:
    """
    Handles context generation using Google's new genai SDK (or a rule-based fallback).
    """
    def __init__(self, use_gemini: bool = True, api_key: str = "AIzaSyChJV8LMOmM40Jwfr4G8pFUemgtrH1OdZ0"):
        self.use_gemini = use_gemini
        self.client = None
        self.last_sequence = ""
        self.cached_response = ""
        
        if self.use_gemini and api_key:
            try:
                # New initialization syntax for google.genai
                self.client = genai.Client(api_key=api_key)
                print("[INFO] Gemini 2.5 Flash initialized successfully via modern SDK.")
            except Exception as e:
                print(f"[WARNING] Failed to initialize Gemini API: {e}. Falling back to rule-based engine.")
                self.use_gemini = False

    def interpret_sequence(self, digit_sequence: List[int]) -> str:
        """Asks the LLM to provide real-world context for the digits."""
        if len(digit_sequence) < 2:
            return "Keep drawing... need more digits."

        sequence_str = "".join(map(str, digit_sequence))
        
        # Check cache to prevent rate-limiting
        if sequence_str == self.last_sequence:
            return self.cached_response

        self.last_sequence = sequence_str

        if self.use_gemini and self.client:
            prompt = (
                f"The user air-drew these digits in sequence: '{sequence_str}'. "
                f"Interpret what this number could mean in the real world (e.g., a phone number, "
                f"a famous year, a PIN code, a mathematical constant). "
                f"Keep your response strictly to 1 or 2 short, punchy sentences."
            )
            try:
                # New generation syntax for google.genai
                response = self.client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=prompt
                )
                self.cached_response = response.text.strip()
                return self.cached_response
            except Exception as e:
                print(f"[ERROR] LLM generation failed: {e}")
                return self._rule_based_fallback(sequence_str)
        else:
            return self._rule_based_fallback(sequence_str)

    def get_correction_suggestion(self, digit: int, confidence: float, all_probs: List[float]) -> str:
        if confidence >= 0.85:
            return f"Confident prediction: {digit}"
            
        sorted_indices = sorted(range(len(all_probs)), key=lambda i: all_probs[i], reverse=True)
        second_best_digit = sorted_indices[1]
        
        return f"Low confidence on {digit}. Could also be {second_best_digit}?"

    def _rule_based_fallback(self, sequence_str: str) -> str:
        length = len(sequence_str)
        if length == 3:
            return f"{sequence_str}: Could be an area code or emergency number."
        elif length == 4:
            return f"{sequence_str}: Looks like a PIN code or a specific year."
        elif length == 7:
            return f"{sequence_str}: Looks like a standard local phone number."
        elif length == 10:
            return f"{sequence_str}: Likely a full phone number with area code."
        else:
            return f"Sequence '{sequence_str}' captured successfully."