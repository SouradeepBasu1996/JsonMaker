from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import requests
import re
import json
import os

# === CONFIGURATION ===

OLLAMA_API_URL = os.environ.get("OLLAMA_API_URL", "http://localhost:11434")   # Update if your Ollama runs elsewhere
OLLAMA_MODEL = "llama3.2"  # Change here to your desired Ollama model name

# === PYDANTIC MODELS ===

class MicroserviceItem(BaseModel):
    name: str
    description: str
    classes: List[str]

class MicroserviceResult(BaseModel):
    result: dict

# === FASTAPI APP ===

app = FastAPI(
    title="Microservice Analyzer (Ollama Llama3.2)",
    description="Analyze Java microservices and produce intelligent JSON summaries using Ollama's Llama3.2 model",
    version="1.0.0"
)

# === UTILITY: Call Ollama's Llama3.2 model for prompt completion ===

def call_ollama_llama3_2(prompt: str) -> str:
    """
    Calls Ollama LLM API with the given prompt and returns model output text.
    """
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "top_p": 1,
            "max_tokens": 2048
        }
    }
    try:
        response = requests.post(f"{OLLAMA_API_URL}/api/generate", json=payload)
        response.raise_for_status()
        data = response.json()
        return data.get("response") or data.get("output") or ""
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama API error: {e}")

# === ENDPOINT ===

@app.post("/construct-json")
def analyze_microservices(request: List[MicroserviceItem]):
    """
    Accepts a list of microservice input specs, returns a list of analyzed JSON summaries via Ollama Llama3.2.
    """
    results = []
    for micro in request:
        # ==== Prompt construction ====
        prompt = f"""You are an assistant that generates a JSON summary for a microservice based on Java code and its context.

Below are the monolithic code file paths (Java class references, full code content may be loaded separately):
{chr(10).join(micro.classes)}

Microservice name: {micro.name}
Description: {micro.description}

Analyze these class references and imagine you have access to their Java source. Fill the following JSON template with realistic, code-accurate values:

{{
  "projectName": "string",
  "groupId": "string",
  "artifactId": "string",
  "microserviceDetailsList": [
    {{
      "microserviceName": "string",
      "groupId": "string",
      "artifactId": "string",
      "description": "string",
      "controllerModel": {{
        "controllerClassName": "string",
        "restControllerEndpoint": "string",
        "controllerMethods": [
          {{
            "methodName": "string",
            "returnType": "string",
            "methodArguments": [
              {{
                "argumentName": "string",
                "dataType": "string",
                "parameterAnnotation": "string"
              }}
            ],
            "httpMethod": "string",
            "endPoint": "string",
            "description": "string"
          }}
        ]
      }},
      "serviceClassName": "string",
      "entity": {{
        "entityName": "string",
        "entityFields": [
          {{
            "fieldName": "string",
            "dataType": "string"
          }}
        ]
      }},
      "portNumber": "string",
      "dataSourceDetails": {{
        "portNumber": "string",
        "databaseName": "string",
        "userName": "string",
        "password": "string"
      }},
      "dependentOn": "string"
    }}
  ]
}}
Your response must ONLY be a valid JSON object, parseable by Python's json.loads().
"""
        # ==== Call Ollama ====
        llm_output = call_ollama_llama3_2(prompt)
        # ==== Try to extract a JSON object ====
        match = re.search(r"\{.*\}", llm_output, re.DOTALL)
        json_result = None
        if match:
            try:
                json_result = json.loads(match.group(0))
            except Exception:
                json_result = None
        if not json_result:
            # fallback: deliver the raw text so client can debug/prompt tune
            json_result = {"raw_output": llm_output}
        results.append(json_result)
    return results

# === HEALTH CHECK ENDPOINT ===

@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "ollama_model": OLLAMA_MODEL}
