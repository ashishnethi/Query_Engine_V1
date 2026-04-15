import streamlit as st
import httpx
import json
from typing import Dict, Any

# Configure Streamlit page
st.set_page_config(
    page_title="Query Engine Comparison",
    page_icon="",
    layout="wide"
)

# API configuration
API_BASE_URL = "http://localhost:8000"

def call_api(version: str, description: str) -> Dict[str, Any]:
    """Call the FastAPI endpoint for the specified version"""
    try:
        with httpx.Client() as client:
            response = client.post(
                f"{API_BASE_URL}/{version}/query-engine",
                json={"description": description},
                timeout=30.0
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return {"error": f"API Error: {response.status_code} - {response.text}"}
                
    except httpx.ConnectError:
        return {"error": "Could not connect to FastAPI server. Make sure it's running on http://localhost:8000"}
    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}"}

def format_query_plan(plan: Dict[str, Any]) -> str:
    """Format the query plan for display"""
    if "error" in plan:
        return f"**Error:** {plan['error']}"
    
    try:
        linkedin_obj = plan.get("query_plan", {}).get("linkedin", {}).get("objective", "N/A")
        reddit_obj = plan.get("query_plan", {}).get("reddit", {}).get("objective", "N/A")
        
        linkedin_queries = plan.get("query_plan", {}).get("linkedin", {}).get("search_queries", [])
        reddit_queries = plan.get("query_plan", {}).get("reddit", {}).get("search_queries", [])
        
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
st.title("Query Engine Comparison Tool")
st.markdown("Compare V1 (Enhanced) vs V2 (Original) query generation")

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
            # Call both APIs
            v1_result = call_api("v1", user_description)
            v2_result = call_api("v2", user_description)
        
        # Display results side by side
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("V1 - Enhanced Prompt")
            st.markdown(format_query_plan(v1_result))
            
            # Show raw JSON if needed
            if st.checkbox("Show V1 Raw JSON", key="v1_raw"):
                st.json(v1_result)
        
        with col2:
            st.subheader("V2 - Original Prompt")
            st.markdown(format_query_plan(v2_result))
            
            # Show raw JSON if needed
            if st.checkbox("Show V2 Raw JSON", key="v2_raw"):
                st.json(v2_result)

# Instructions
st.markdown("---")
st.header("How to use:")
st.markdown("""
1. **Start the FastAPI server first:**
   ```bash
   uvicorn main:app --reload --port 8000
   ```

2. **Run this Streamlit app:**
   ```bash
   streamlit run streamlit_app.py
   ```

3. **Enter your audience description** and click "Generate Query Plans"

4. **Compare the results** - V1 uses enhanced prompts with more detailed objectives, V2 uses the original prompt structure.
""")

# Status indicator
try:
    with httpx.Client() as client:
        response = client.get(f"{API_BASE_URL}/docs", timeout=5.0)
        if response.status_code == 200:
            st.success("FastAPI server is running!")
        else:
            st.warning("FastAPI server may not be running properly")
except:
    st.error("FastAPI server is not running. Start it with: uvicorn main:app --reload --port 8000")
