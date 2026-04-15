import streamlit as st
import json
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Configure Streamlit page
st.set_page_config(
    page_title="Query Engine Comparison",
    page_icon="",
    layout="wide"
)

# Initialize OpenAI client
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_KEY:
    st.error("OPENAI_API_KEY not found in .env file!")
    st.stop()

client = OpenAI(api_key=OPENAI_KEY)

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
    "include_domains": ["linkedin.com/in"],
    "mode": "one-shot",
    "max_results": 10
  },
  "reddit": {
    "objective": "Detailed instruction focused on community intent and technical discussion topics.",
    "search_queries": ["string"],
    "include_domains": ["reddit.com/r"],
    "mode": "one-shot",
    "max_results": 5
  }
}"""

# --- Query Architect Functions ---
def validate_query_plan(plan: dict):
    """Validate the query plan structure"""
    required_keys = ["linkedin", "reddit"]
    
    for key in required_keys:
        if key not in plan:
            raise ValueError(f"Missing key: {key}")
        
        for subkey in ["objective", "search_queries", "include_domains", "mode", "max_results"]:
            if subkey not in plan[key]:
                raise ValueError(f"Missing {subkey} in {key}")
    
    return plan

def architect_queries(user_input: str, version: str = "v2"):
    """Generate query plans using OpenAI"""
    
    # Select the appropriate system prompt based on version
    if version == "v1":
        system_prompt = V1_SYSTEM_PROMPT
    elif version == "v2":
        system_prompt = V2_SYSTEM_PROMPT
    else:
        raise ValueError(f"Unsupported version: {version}. Use 'v1' or 'v2'.")
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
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
        st.error(f"Architect Error: {str(e)}")
        raise

def format_query_plan(plan: dict, version: str) -> str:
    """Format the query plan for display"""
    if "error" in plan:
        return f"**Error:** {plan['error']}"
    
    try:
        linkedin_obj = plan.get("linkedin", {}).get("objective", "N/A")
        reddit_obj = plan.get("reddit", {}).get("objective", "N/A")
        
        linkedin_queries = plan.get("linkedin", {}).get("search_queries", [])
        reddit_queries = plan.get("reddit", {}).get("search_queries", [])
        
        result = f"""
**LinkedIn Objective:**
{linkedin_obj}

**LinkedIn Search Queries:**
{chr(10).join([f"- {q}" for q in linkedin_queries]) if linkedin_queries else "No queries"}

---

**Reddit Objective:**
{reddit_obj}

**Reddit Search Queries:**
{chr(10).join([f"- {q}" for q in reddit_queries]) if reddit_queries else "No queries"}
"""
        return result
    except Exception as e:
        return f"**Error formatting results:** {str(e)}"

# UI Components
st.title("Query Engine Tool")
st.markdown("Generate search objectives and queries for audience creation")

# Input section
st.header("Input")
user_description = st.text_area(
    "Describe your target audience:",
    placeholder="Example: Senior product managers at SaaS companies who are responsible for user acquisition and retention...",
    height=100
)

# Generate button
if st.button("Generate Query Plans", type="primary"):
    if not user_description.strip():
        st.error("Please enter a description of your target audience")
    else:
        # Show loading spinner
        with st.spinner("Generating query plans..."):
            try:
                # Generate both versions
                v1_plan = architect_queries(user_description, version="v1")
                v2_plan = architect_queries(user_description, version="v2")
                
                # Display results side by side
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Version 1")
                    st.markdown(format_query_plan(v1_plan, "v1"))
                
                with col2:
                    st.subheader("Version 2")
                    st.markdown(format_query_plan(v2_plan, "v2"))
                        
            except Exception as e:
                st.error(f"Failed to generate query plans: {str(e)}")

# Instructions
st.markdown("---")
st.header("Understanding the Results:")
st.markdown("""
### **Objective (Semantic Intent)**
This is for the "AI Brain" of Parallel. It uses this to rank and compress web results based on your specific research goal. It's what makes the search "agentic" rather than just keyword-matching.

### **Search Queries (Recall Breadth)**
These are for the "Crawler." They ensure Parallel's index looks in the right corners of the web to find the candidate URLs that the AI then filters using the objective.
""")

