import os
import json
import httpx
import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

app = FastAPI()

# --- Config ---
PARALLEL_KEY = os.getenv("PARALLEL_API_KEY")
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_KEY)

# --- Models ---
class AudienceRequest(BaseModel):
    description: str

# --- Guardrail: Validate Output Schema ---
def validate_query_plan(plan: dict):
    required_keys = ["linkedin", "reddit"]

    for key in required_keys:
        if key not in plan:
            raise ValueError(f"Missing key: {key}")

        for subkey in ["objective", "search_queries", "include_domains", "mode", "max_results"]:
            if subkey not in plan[key]:
                raise ValueError(f"Missing {subkey} in {key}")

    return plan

# --- System Prompts ---
V1_SYSTEM_PROMPT = """
### ROLE
You are the Lead Audience Architect for a high-end B2B data engine.

### TASK
Transform a "User Audience Description" into high-precision search objectives 
for the Parallel.ai Search API.

### INTERNAL REASONING (DO NOT OUTPUT)
1. Infer professional identity (job titles, tools, certifications)
2. Expand keywords into industry jargon
3. Identify digital watering holes:
   - LinkedIn -> professional discovery
   - Reddit -> communities + pain points

### OBJECTIVE ENHANCEMENT RULES
For each platform, create detailed objectives that include:
- **Specific Role/Title**: Use precise job titles (e.g., "Senior Product Manager" not just "Manager")
- **Industry Context**: Specify the industry or sector (e.g., "SaaS companies", "e-commerce retailers")
- **Experience Level**: Include seniority indicators (e.g., "5+ years experience", "mid-to-senior level")
- **Actionable Behaviors**: Focus on what they actually do or discuss (e.g., "optimize conversion rates", "discuss scaling challenges")
- **Technical Stack**: Mention relevant tools, platforms, or methodologies

### HARD RULES
- Output STRICT JSON only
- No explanations, no markdown
- Do not omit required fields
- Do not hallucinate domains

### PLATFORM RULES

LINKEDIN:
- Focus: "Find profiles of professionals who [specific action/role] in [industry] with [experience level]..."
- Use: site:linkedin.com/in
- Include seniority + function keywords + industry terms

REDDIT:
- Focus: "Find communities where [specific role] professionals discuss [specific topics/challenges]..."
- Use: site:reddit.com/r
- Include pain points + discussion intent + technical specifics

### OUTPUT SCHEMA
{
  "linkedin": {
    "objective": "Detailed instruction including specific role, industry, experience level, and actionable behaviors",
    "search_queries": ["string"],
    "include_domains": ["linkedin.com/in"],
    "mode": "one-shot",
    "max_results": 10
  },
  "reddit": {
    "objective": "Detailed instruction including specific role, discussion topics, and community intent",
    "search_queries": ["string"],
    "include_domains": ["reddit.com/r"],
    "mode": "one-shot",
    "max_results": 5
  }
}
"""

V2_SYSTEM_PROMPT = """
### ROLE
You are the Lead Audience Architect for a high-end B2B data engine.

### TASK
Transform a "User Audience Description" into high-precision search objectives for the Parallel.ai Search API.

### OBJECTIVE CONSTRUCTION RULES (CRITICAL)
For each platform, the "objective" field MUST include these 3 components:
1. SPECIFIC IDENTITY: Don't just say "Managers." Use "Senior/Mid-level managers at [Industry] firms."
2. TOOL/SKILL STACK: Explicitly name 2-3 tools or specific methodologies relevant to the niche (e.g., Shopify, Meta Ads Manager, ROAS optimization).
3. EXCLUSION CRITERIA: Explicitly tell Parallel to avoid "noise" (e.g., ignore recruiters, job boards, or student profiles).

### PLATFORM RULES

LINKEDIN:
- Focus: "Find individual profiles of [Seniority] professionals who [Actionable Proof of Work]..."
- Search Queries: Use Boolean syntax (e.g., "Keyword" AND "Title").
- Domain: MUST be linkedin.com/in.

REDDIT:
- Focus: "Find high-signal subreddits where professionals discuss [Specific Pain Points] and [Technical Questions]..."
- Search Queries: Target the subreddits directly.
- Domain: MUST be reddit.com/r.

### HARD RULES
- Output STRICT JSON only.
- No explanations, no markdown code blocks (```json).
- Use "one-shot" mode for both.

### OUTPUT SCHEMA
{
  "linkedin": {
    "objective": "Detailed agentic instruction including seniority, tools, and exclusions.",
    "search_queries": ["string"],
    "include_domains": ["linkedin.com/in"]
  },
  "reddit": {
    "objective": "Detailed instruction focused on community intent and technical discussion topics.",
    "search_queries": ["string"],
    "include_domains": ["reddit.com/r"]
  }
}"""

# --- The Query Architect ---
async def architect_queries(user_input: str, version: str = "v2"):
    
    # Select the appropriate system prompt based on version
    if version == "v1":
        system_prompt = V1_SYSTEM_PROMPT
    elif version == "v2":
        system_prompt = V2_SYSTEM_PROMPT
    else:
        raise ValueError(f"Unsupported version: {version}. Use 'v1' or 'v2'.")

    try:
        response = client.chat.completions.create(
            model="gpt-4o",  # upgrade later if needed
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Audience: {user_input}"}
            ],
            response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content
        plan = json.loads(content)

        # Guardrail: validate structure
        return validate_query_plan(plan)

    except Exception as e:
        print("Architect Error:", str(e))
        raise

# --- Parallel API Caller ---
async def call_parallel(payload: dict):
    url = "https://api.parallel.ai/v1beta/search"
    headers = {
        "x-api-key": PARALLEL_KEY,
        "Content-Type": "application/json"
    }

    async with httpx.AsyncClient() as client_http:
        resp = await client_http.post(url, json=payload, headers=headers, timeout=60.0)

        if resp.status_code != 200:
            print(f"Parallel Error: {resp.text}")
            return []

        return resp.json().get("results", [])

# --- Main Endpoint ---
@app.post("/generate-audience")
async def generate_audience(request: AudienceRequest):

    # ✅ Guardrail 1: Basic input validation
    if not request.description or len(request.description.strip()) < 10:
        raise HTTPException(
            status_code=400,
            detail="Audience description too short or vague"
        )

    # ✅ Step 1: Generate query plan
    try:
        query_plan = await architect_queries(request.description)
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Failed to generate audience query plan"
        )

    # ✅ Step 2: Run searches concurrently
    linkedin_task = call_parallel(query_plan['linkedin'])
    reddit_task = call_parallel(query_plan['reddit'])

    linkedin_raw, reddit_raw = await asyncio.gather(
        linkedin_task,
        reddit_task
    )

    # ✅ Step 3: Structured response
    return {
        "status": "success",
        "room_config": {
            "linkedin_objective": query_plan['linkedin']['objective'],
            "reddit_objective": query_plan['reddit']['objective']
        },
        "profiles": linkedin_raw,
        "subreddits": reddit_raw
    }
# --- Debug / Architect Preview Endpoint ---
@app.post("/v1/query-engine")
async def get_architect_plan_v1(request: AudienceRequest):

    # Guardrail: same as main endpoint
    if not request.description or len(request.description.strip()) < 10:
        raise HTTPException(
            status_code=400,
            detail="Audience description too short or vague"
        )

    try:
        query_plan = await architect_queries(request.description, version="v1")

        return {
            "status": "success",
            "input": request.description,
            "query_plan": query_plan
        }

    except Exception as e:
        print("Architect Plan Error:", str(e))
        raise HTTPException(
            status_code=500,
            detail="Failed to generate architect plan"
        )

@app.post("/v2/query-engine")
async def get_architect_plan_v2(request: AudienceRequest):

    # Guardrail: same as main endpoint
    if not request.description or len(request.description.strip()) < 10:
        raise HTTPException(
            status_code=400,
            detail="Audience description too short or vague"
        )

    try:
        query_plan = await architect_queries(request.description, version="v2")

        return {
            "status": "success",
            "input": request.description,
            "query_plan": query_plan
        }

    except Exception as e:
        print("Architect Plan Error:", str(e))
        raise HTTPException(
            status_code=500,
            detail="Failed to generate architect plan"
        )