
import streamlit as st
import os
import json
from agno.agent import Agent # Corrected import for Agent
from agno.models.openai import OpenAIChat
from agno.models.groq import Groq # Corrected import from GroqChat to Groq
from agno.tools.firecrawl import FirecrawlTools

# 2. Set the Streamlit page configuration
st.set_page_config(
    page_title='Deep Research Agent',
    page_icon='🔍',
    layout='wide'
)

# 3. Add a main title for the application
st.title('🔍 AI-Powered Deep Research')

# Input section
st.header('Your Research Query')

# 4. Create a text area for the user to input their 'Research Query'
research_query = st.text_area(
    'Enter your research question or topic here:',
    height=150,
    placeholder='e.g., "What are the latest advancements in quantum computing and their potential impact on AI?"'
)

# 5. Add radio buttons or a selectbox for the user to choose their 'LLM Provider'
llm_provider = st.radio(
    'Select your preferred LLM Provider:',
    ('OpenAI', 'Groq'),
    index=0, # Default to OpenAI
    horizontal=True
)

# 6. In the sidebar or main area, create text input fields for API keys
st.sidebar.title('API Key Configuration')
openai_api_key = st.sidebar.text_input('OpenAI API Key', type='password')
groq_api_key = st.sidebar.text_input('Groq API Key', type='password')
firecrawl_api_key = st.sidebar.text_input('Firecrawl API Key', type='password')

# 7. Add a 'Submit' button
submit_button = st.button('Start Research 🚀')

# 8. Create empty containers or placeholders for output
st.header('Research Results')

# Initialize placeholders for results
findings_placeholder = st.empty()
confidence_placeholder = st.empty()
context_placeholder = st.empty()
citations_placeholder = st.empty()
next_steps_placeholder = st.empty()

# Display initial empty states or instructions
with findings_placeholder.container():
    st.subheader('Research Findings')
    st.info('Your research findings will appear here.')

with confidence_placeholder.container():
    st.subheader('Confidence Score')
    st.info('The confidence score of the findings will be displayed here.')

with context_placeholder.container():
    st.subheader('Context')
    st.expander('Click to view the context used for research').info('Relevant context and source material will be shown here.')

with citations_placeholder.container():
    st.subheader('Citations')
    st.expander('Click to view citations').info('Citations for the information will be listed here.')

with next_steps_placeholder.container():
    st.subheader('Suggestions for Next Steps')
    st.info('Suggestions for further research or actions will appear here.')

# This part of the code would normally be executed when the submit button is pressed
# For now, it just demonstrates the UI layout.
if submit_button:
    if not research_query:
        st.error('Please enter a research query to start.')
    elif (llm_provider == 'OpenAI' and not openai_api_key) or \
         (llm_provider == 'Groq' and not groq_api_key):
        st.error(f'Please provide your {llm_provider} API Key.')
    elif not firecrawl_api_key:
        st.error('Please provide your Firecrawl API Key.')
    else:
        st.success('Research initiated! Results will appear below.')

        # Set API keys as environment variables
        os.environ['OPENAI_API_KEY'] = openai_api_key
        os.environ['GROQ_API_KEY'] = groq_api_key
        os.environ['FIRECRAWL_API_KEY'] = firecrawl_api_key

        # Instantiate LLM client based on selection
        llm = None
        if llm_provider == 'OpenAI':
            llm = OpenAIChat(model='gpt-4-turbo')
        elif llm_provider == 'Groq':
            llm = Groq(model='llama3-70b-8192') # Changed from GroqChat to Groq

        if llm:
            # Instantiate FirecrawlTools
            firecrawl_tools = FirecrawlTools()

            # Instantiate agno.Agent (DeepResearchAgent)
            agent = Agent(
                llm=llm,
                tools=[firecrawl_tools],
                persona="You are an expert research assistant capable of performing deep web research and summarizing findings."
            )

            research_instructions = """
You are an expert research assistant. Your primary goal is to perform deep web research on the user's query and provide structured, accurate, and relevant findings.

Follow these steps diligently:
1.  **Deconstruct the Query**: Begin by thoroughly understanding the `research_query`. If it involves multiple facets or is broad, break it down into a series of focused sub-questions or keywords suitable for web search.
2.  **Execute Targeted Searches**: Utilize the `FirecrawlTools.search()` tool to perform comprehensive web searches for each sub-question or keyword. Aim to identify diverse and credible sources such as academic articles, reputable news outlets, official reports, and expert blogs.
3.  **Extract Detailed Information**: For the most relevant search results, use the `FirecrawlTools.scrape()` tool to extract the full content of the web pages. This ensures you gather all necessary details and context.
4.  **Synthesize and Analyze Information**:
    *   Carefully review all collected information.
    *   Synthesize the data to answer the `research_query` and its sub-questions.
    *   Identify common themes, conflicting viewpoints, and crucial statistics.
    *   Cross-reference information from multiple sources to validate facts and ensure accuracy.
    *   Highlight any gaps in information or areas where further research might be needed.
5.  **Determine Confidence Level**: Based on the thoroughness of your research, the number and credibility of your sources, and the consistency of the information, assign a confidence score (e.g., 1-100 or 'High', 'Medium', 'Low') to your overall findings.
6.  **Document Context and Citations**: For each significant finding or piece of information, record the exact URL from which it was obtained and, if possible, a brief relevant snippet of text. This forms your context and citation list.
7.  **Propose Next Steps**: Based on your research, suggest logical next steps. These could include recommendations for further investigation, potential solutions, or unanswered questions that emerged during your research.

**Crucial Output Requirement**:
Your final response MUST be a JSON object conforming to the following structure. Do not include any other text or markdown outside this JSON block. This strict format is essential for the application to parse your output correctly.

```json
{
    "findings": "A comprehensive, well-structured summary of all research findings, directly addressing the initial query and its sub-questions. Ensure clarity, objectivity, and conciseness.",
    "confidence_score": "Your assessed confidence level (e.g., 85 or 'High').",
    "context": [
        {"url": "The full URL of a source used for a specific finding", "snippet": "A short, direct quote or summary of the relevant text from this URL"}
    ],
    "citations": [
        "The full URL of source 1"
    ],
    "next_steps": "A list of suggestions for follow-up actions, areas for deeper exploration, or practical applications of the findings."
}
```
"""

            st.write("Agent initialized and ready to research!")
            with st.spinner('Performing deep research... This may take a few moments.'):
                try:
                    research_output_str = agent.run(
                        research_query,
                        instructions=research_instructions
                    )
                    st.session_state['research_output'] = research_output_str
                    st.success('Research completed!')
                except Exception as e:
                    st.error(f"An error occurred during research: {e}")
        else:
            st.error("LLM provider not configured correctly.")

# Display results if available in session state (for re-runs)
if 'research_output' in st.session_state:
    try:
        # Parse the JSON output
        parsed_output = json.loads(st.session_state['research_output'])

        # Extract data
        findings = parsed_output.get('findings', 'N/A')
        confidence_score = parsed_output.get('confidence_score', 'N/A')
        context = parsed_output.get('context', [])
        citations = parsed_output.get('citations', [])
        next_steps = parsed_output.get('next_steps', 'N/A')

        with findings_placeholder.container():
            st.subheader('Research Findings')
            st.write(findings)

        with confidence_placeholder.container():
            st.subheader('Confidence Score')
            st.metric(label="Confidence", value=confidence_score)

        with context_placeholder.container():
            st.subheader('Context')
            with st.expander('Click to view the context used for research'):
                if context:
                    for item in context:
                        st.markdown(f"**URL:** {item.get('url', 'N/A')}")
                        st.markdown(f"**Snippet:** {item.get('snippet', 'N/A')}")
                        st.markdown("---")
                else:
                    st.info('No context available.')

        with citations_placeholder.container():
            st.subheader('Citations')
            with st.expander('Click to view citations'):
                if citations:
                    for citation in citations:
                        st.markdown(f"- {citation}")
                else:
                    st.info('No citations available.')

        with next_steps_placeholder.container():
            st.subheader('Suggestions for Next Steps')
            st.write(next_steps)

    except json.JSONDecodeError:
        st.error("Failed to parse research output as JSON. Displaying raw output.")
        with findings_placeholder.container():
            st.subheader('Raw Research Output (JSON parsing failed)')
            st.code(st.session_state['research_output'], language='json')
    except Exception as e:
        st.error(f"An unexpected error occurred while displaying results: {e}")
