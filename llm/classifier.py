import json
from openai import OpenAI
from google import genai
from google.genai import types, errors
import time
from pydantic import BaseModel, Field, ConfigDict
from openai.types.chat import ChatCompletionMessageParam
from config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL
)
from logger import logger


class Classification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str = Field(description="The single best ontology category.")
    confidence: float = Field(description="Classification confidence from 0 to 1.", ge=0, le=1)
    reason: str = Field(description="Concise explanation for the classification.")


def build_prompt(clause, categories, semantic_context, graph_context):
    category_text = "\n".join(
        f"- {item['name']}: {item['description']}"
        for item in categories
    )

    semantic_text = "\n".join(
        f"- {item['text']} | "
        f"similarity={item['score']:.3f} | "
        f"dataset={item['metadata'].get('dataset')} | "
        f"labels={item['metadata'].get('dataset_categories', [])}"
        for item in semantic_context
    )

    graph_text = "\n".join(
        f"- {item['text']} | "
        f"source={item['document']} | "
        f"page={item['page']} | "
        f"related_categories={item['related_categories']}"
        for item in graph_context
    )

    system_prompt = """You are a legal clause classification system.
        Classify the supplied clause into exactly one category from the ontology.
        Use the clause itself as primary evidence.
        Use dataset examples and legal graph context as supporting evidence.
        Never invent categories.
        Do not provide legal advice.
        Return the requested structured result.
        Your response must contain exactly three fields:
        category, confidence, and reason.

        Never generate additional fields.
        Do not calculate or return risk scores.
        Do not return score_method or classification_method."""

    user_prompt = f"""CLAUSE:
        {clause}

        AVAILABLE CATEGORIES:
        {category_text}

        SIMILAR DATASET EXAMPLES:
        {semantic_text or "None"}

        LEGAL GRAPH CONTEXT:
        {graph_text or "None"}

        Choose exactly one category."""

    return system_prompt, user_prompt


def validate_result(result, categories):
    valid_categories = {item["name"] for item in categories}

    if result.category not in valid_categories:
        raise ValueError(
            f"Invalid category returned by LLM: {result.category}"
        )

    if not 0 <= result.confidence <= 1:
        raise ValueError("Invalid confidence score.")

    return result.model_dump()



class GroqClassifier:
    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not configured.")

        self.client = OpenAI(
            api_key=GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = GROQ_MODEL

    def classify(self, clause, categories, semantic_context, graph_context):
        system_prompt, user_prompt = build_prompt(
            clause, categories, semantic_context, graph_context
        )

        category_names = [item["name"] for item in categories]

        schema = {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": category_names
                },
                "confidence": {
                    "type": "number"
                },
                "reason": {
                    "type": "string"
                }
            },
            "required": ["category", "confidence", "reason"],
            "additionalProperties": False
        }

        output_instruction = """
        OUTPUT REQUIREMENTS:
        Return exactly one JSON object with these three fields:
        1. category: one category from the available ontology.
        2. confidence: a number between 0 and 1.
        3. reason: a concise explanation.

        Do not include any other fields.
        In particular, do not include score_method, risk_score,
        classification_method, or provider.
        Do not return Markdown or text outside the JSON object.
        """

        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system_prompt + "\n" + output_instruction},
            {"role": "user", "content": user_prompt}
        ]

        # First attempt: strict JSON Schema.
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_completion_tokens=1024,
                reasoning_effort="low",
                response_format={
                    "type": "json_object"
                    # "type": "json_schema",
                    # "json_schema": {
                    #     "name": "clause_classification",
                    #     "strict": True,
                    #     "schema": schema
                    # }
                }
            )

            content = response.choices[0].message.content

            if not content:
                raise ValueError("Groq returned an empty response.")

            result = Classification.model_validate_json(content)
            return validate_result(result, categories)

        except Exception as error:
            if "json_validate_failed" not in str(error).lower():
                raise

            logger.warning(
                "Groq strict JSON generation failed; switching to JSON mode",
                extra={
                    "event": "groq_json_fallback",
                    "data": {"error": str(error)}
                }
            )

        # Fallback: JSON Object Mode with Pydantic validation.
        for attempt in range(2):
            try:
                retry_messages = messages.copy()

                if attempt == 1:
                    retry_messages.append({
                        "role": "user",
                        "content": (
                            "Your previous response did not satisfy the required "
                            "output structure. Return only valid JSON with exactly "
                            "these keys: category, confidence, reason. "
                            "Do not add any other keys."
                        )
                    })

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=retry_messages,
                    temperature=0.1,
                    max_completion_tokens=1024,
                    reasoning_effort="low",
                    response_format={"type": "json_object"}
                )

                content = response.choices[0].message.content

                if not content:
                    raise ValueError("Groq returned an empty response.")

                result = Classification.model_validate_json(content)
                return validate_result(result, categories)

            except Exception as error:
                logger.warning(
                    "Groq JSON fallback attempt failed",
                    extra={
                        "event": "groq_json_fallback_failure",
                        "data": {
                            "attempt": attempt + 1,
                            "error": str(error)
                        }
                    }
                )

                if attempt == 1:
                    raise

        raise RuntimeError("Groq classification failed.")


class GeminiClassifier:
    def __init__(self):
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not configured.")

        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model = GEMINI_MODEL

    def classify(self, clause, categories, semantic_context, graph_context):
        system_prompt, user_prompt = build_prompt(
            clause, categories, semantic_context, graph_context
        )

        for attempt in range(2):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=f"{system_prompt}\n\n{user_prompt}",
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1
                    )
                )

                if not response.text:
                    raise ValueError("Gemini returned an empty response.")

                result = Classification.model_validate_json(response.text)
                return validate_result(result, categories)

            except errors.ServerError as error:
                logger.warning(
                    "Gemini server error",
                    extra={
                        "event": "gemini_server_error",
                        "data": {
                            "attempt": attempt + 1,
                            "max_attempts": 3,
                            "error": str(error)
                        }
                    }
                )

                if attempt == 1:
                    raise

                time.sleep(3 * (attempt + 1))