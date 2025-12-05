# components/gemini_client.py

from google import genai
from google.genai import types
import json
import os
from typing import List, Dict, Any

# Define the structured output for career prediction
CAREER_PREDICTION_SCHEMA = {
    "type": "object",
    "properties": {
        "careers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name of the suggested career."},
                    "confidence": {"type": "integer", "description": "Match confidence (0-100%)."},
                    "reasoning": {"type": "string", "description": "A 2-3 sentence explanation of the match."},
                    "skills": {"type": "array", "items": {"type": "string"}, "description": "Key skills aligning with this career."}
                },
                "required": ["name", "confidence", "reasoning", "skills"]
            }
        }
    }
}

class GeminiClient:
    """
    A class to manage all interactions with the Gemini API.
    """
    def __init__(self):
        self.client: genai.Client = None
        self.model = 'gemini-2.5-flash'
        self.question_aspects = [
            "interests", "passions", "technical skills", "soft skills", 
            "work environment preference", "work style preference", 
            "education background", "experience background", 
            "problem-solving approach", "long-term goals and values"
        ]

    def initialize_gemini(self):
        """Initializes the Gemini client from the environment variable."""
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables.")
        self.client = genai.Client(api_key=api_key)

    def _generate_content(self, prompt: str, history: List[Dict[str, Any]] = None, config: types.GenerateContentConfig = None) -> str:
        """Internal helper for making a Gemini API call."""
        if not self.client:
            raise Exception("Gemini client not initialized.")
        
        contents = history if history else [{"role": "user", "parts": [prompt]}]
        if not history:
            contents = [{"role": "user", "parts": [prompt]}]
        else:
             # The history in app.py is Q-A pairs, but the model expects it to be Q then A
             # We reverse the order of Q&A to A&Q for correct chat flow
             # User messages are answers, Model messages are questions
             contents_for_api = []
             for entry in history:
                 # Flip roles for the API call: the bot's Q is 'model', the user's A is 'user'
                 api_role = "model" if entry['role'] == 'model' else "user"
                 contents_for_api.append(types.Content(role=api_role, parts=entry['parts']))
             contents = contents_for_api
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
            return response.text
        except Exception as e:
            print(f"Gemini API Error: {e}")
            raise

    def generate_first_question(self) -> str:
        """Generates the initial, broad question to start the interview."""
        aspect = self.question_aspects[0]
        prompt = f"""
        You are a friendly, professional career counselor conducting an interview. 
        Generate the first insightful, broad, and open-ended question (question #1 of 10) to help predict the user's ideal career. 
        The question should focus on their **{aspect}** and be concise (1-2 sentences).

        Return ONLY the question text.
        """
        return self._generate_content(prompt)

    def generate_next_question(self, conversation_history: List[Dict[str, Any]], question_number: int) -> str:
        """Generates a contextual follow-up question."""
        if question_number > len(self.question_aspects):
             # Should not happen if app.py logic is correct, but as a safeguard
             return "I seem to be out of questions! Let's move to analysis."
             
        aspect = self.question_aspects[question_number - 1]
        
        # Prepare the context prompt
        context_prompt = f"""
        You are a friendly, professional career counselor conducting an interview. Based on the conversation so far:
        {conversation_history}

        Generate the next insightful question (question #{question_number} of 10) that will help predict the user's ideal career. The question should:
        - Be open-ended and conversational
        - Build upon previous answers
        - Focus on **{aspect}**
        - Be concise (1-2 sentences)

        Return ONLY the question text.
        """
        
        # Note: The `_generate_content` will handle combining the context_prompt 
        # with the chat history for the API call.
        return self._generate_content(context_prompt, history=conversation_history)

    def predict_careers(self, all_questions_and_answers: str) -> str:
        """Analyzes all responses and predicts careers using structured JSON output."""
        prompt = f"""
        Analyze this career counseling interview, which is a full transcript of 10 questions and answers:
        {all_questions_and_answers}

        Based on the responses, predict the top 5 most suitable careers/professions. For each career, provide:
        1. Career name
        2. Match confidence (0-100%)
        3. 2-3 sentence reasoning based *only* on the provided answers
        4. Key skills alignment

        Return ONLY the JSON object that conforms to the provided schema.
        """
        
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CAREER_PREDICTION_SCHEMA,
        )
        
        return self._generate_content(prompt, config=config)