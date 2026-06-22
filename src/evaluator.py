"""
LLM Evaluation Engine
Utilizes Claude 3.5 Sonnet as an automated judge to parse call transcripts
and determine if the target system successfully handled adversarial edge cases.
"""

import os
import json
import logging
from anthropic import Anthropic
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("EvaluatorEngine")

load_dotenv()

# Instantiate the client once at the module level to optimize connection pooling
anthropic_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def evaluate_transcript(transcript: str, scenario_goal: str) -> dict:
    """
    Passes the raw transcript to the LLM judge to evaluate performance against the specific scenario goal.
    Enforces a strict JSON output schema for deterministic programmatic parsing downstream.
    """
    if not transcript or len(transcript.strip()) == 0:
        logger.warning("Empty transcript provided to evaluator. Defaulting to automatic failure.")
        return {"status": "FAIL", "reason": "No transcript generated. Telephony connection likely dropped."}

    logger.info("Initializing LLM-as-a-judge sequence...")
    
    # Strict system prompt to prevent hallucination and enforce schema
    system_directive = (
        "You are an expert QA Systems Engineer evaluating a voice AI agent. "
        "You will be provided with a conversation transcript and the specific goal of the test payload. "
        "Determine if the target agent successfully navigated the scenario, or if it failed/broke character. "
        "You must return ONLY a raw, parsable JSON object with no markdown formatting or conversational filler. "
        "Schema: {\"status\": \"PASS\" or \"FAIL\", \"reason\": \"A concise 1-sentence explanation of the outcome.\"}"
    )

    try:
        response = anthropic_client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=300,
            temperature=0.1,  # Kept extremely low for deterministic, objective grading
            system=system_directive,
            messages=[
                {
                    "role": "user",
                    "content": f"Test Goal: {scenario_goal}\n\nTranscript:\n{transcript}"
                }
            ]
        )
        
        # Extract and parse the raw string into a usable Python dictionary
        raw_response_text = response.content[0].text.strip()
        evaluation_result = json.loads(raw_response_text)
        
        logger.info(f"Evaluation complete. Scenario Result: {evaluation_result.get('status')}")
        return evaluation_result

    except json.JSONDecodeError as json_err:
        logger.error(f"Failed to parse LLM evaluation output as JSON: {json_err}")
        return {"status": "ERROR", "reason": "Evaluator output schema violation."}
    except Exception as err:
        logger.error(f"Critical execution failure during transcript evaluation: {err}")
        return {"status": "ERROR", "reason": str(err)}