
import streamlit as st
from agno.agent import Agent
from agno.tools.firecrawl import FirecrawlTools # Corrected import path
from agno.tools.e2b import E2BTools # Corrected import path
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

st.set_page_config(layout="wide")

st.title("Fitness Planner")

# --- BMI Calculation Function ---
def calculate_bmi(weight_kg, height_cm):
    if height_cm <= 0:
        return None
    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)
    return bmi

# --- Agent Definition ---
class FitnessPlannerAgent(Agent):
    def __init__(self, openai_api_key, groq_api_key, firecrawl_api_key, llm_provider='OpenAI'):
        if llm_provider == 'OpenAI':
            if not openai_api_key:
                st.error("OpenAI API Key is required for OpenAI LLM.")
                st.stop()
            llm = ChatOpenAI(api_key=openai_api_key, model="gpt-4o")
        elif llm_provider == 'Groq':
            if not groq_api_key:
                st.error("Groq API Key is required for Groq LLM.")
                st.stop()
            llm = ChatGroq(api_key=groq_api_key, model="llama3-8b-8192") # You can choose other Groq models
        else:
            st.error(f"Unsupported LLM provider: {llm_provider}")
            st.stop()

        if not firecrawl_api_key:
            st.error("Firecrawl API Key is required.")
            st.stop()

        tools = [
            FirecrawlTools(api_key=firecrawl_api_key),
            E2BTools() # E2BTools usually doesn't require an API key unless specified
        ]

        super().__init__(llm=llm, tools=tools, verbose=True)
        st.success("FitnessPlannerAgent initialized successfully!")

# --- Streamlit UI ---
st.markdown("--- Personal Information ---")
height = st.number_input("Height (cm)", min_value=50, max_value=250, value=170)
weight = st.number_input("Weight (kg)", min_value=20, max_value=300, value=70)
age = st.number_input("Age", min_value=1, max_value=120, value=30)
gender = st.selectbox("Gender", ['Male', 'Female', 'Other'])
medical_conditions = st.text_area("Any Medical Conditions? (e.g., diabetes, heart issues)")

st.markdown("--- Fitness Preferences ---")
fitness_goals_options = ['Muscle Gain', 'Weight Loss', 'Flexibility', 'Endurance', 'General Fitness']
fitness_goals = st.multiselect("Fitness Goals", fitness_goals_options, default=['General Fitness'])

journey_options = ['Yoga', 'Gym', 'Calisthenics', 'Running', 'Swimming', 'Cycling', 'Hiking']
preferred_journey = st.multiselect("Preferred Fitness Journey", journey_options, default=['Gym'])

dietary_options = ['Vegetarian', 'Vegan', 'Keto', 'Paleo', 'Gluten-Free', 'Dairy-Free', 'No Preferences']
dietary_preferences = st.multiselect("Dietary Preferences", dietary_options, default=['No Preferences'])

st.markdown("--- API Keys ---")
llm_provider_choice = st.selectbox("Select LLM Provider", ['OpenAI', 'Groq'])
openai_api_key = st.text_input("OpenAI API Key", type='password', key='openai_key')
groq_api_key = st.text_input("Groq API Key", type='password', key='groq_key')
firecrawl_api_key = st.text_input("Firecrawl API Key", type='password', key='firecrawl_key')

submit_button = st.button("Generate Fitness Plan")

# Placeholder for when the plan is generated
if submit_button:
    st.success("Form Submitted! Generating your personalized fitness plan...")

    try:
        # Initialize the agent with collected keys and provider choice
        agent = FitnessPlannerAgent(
            openai_api_key=openai_api_key,
            groq_api_key=groq_api_key,
            firecrawl_api_key=firecrawl_api_key,
            llm_provider=llm_provider_choice
        )
        st.success("Agent initialized and ready to generate plan.")

        # Display user inputs
        st.write(f"Height: {height}cm, Weight: {weight}kg, Age: {age}, Gender: {gender}")
        st.write(f"Medical Conditions: {medical_conditions if medical_conditions else 'None'}")
        st.write(f"Fitness Goals: {', '.join(fitness_goals)}")
        st.write(f"Preferred Journey: {', '.join(preferred_journey)}")
        st.write(f"Dietary Preferences: {', '.join(dietary_preferences)}")
        st.write(f"LLM Provider: {llm_provider_choice}")

        # Calculate and display BMI
        bmi = calculate_bmi(weight, height)
        if bmi:
            st.write(f"Your calculated BMI is: {bmi:.2f}")
        else:
            st.warning("Could not calculate BMI. Please ensure height is greater than 0.")

        # Construct prompt for health risk assessment
        health_assessment_prompt = f"""Generate a basic health risk assessment and general advice (not medical advice) for a {age}-year-old {gender} with the following information:
        - Current weight: {weight} kg
        - Current height: {height} cm
        - Calculated BMI: {bmi:.2f}
        - Reported Medical Conditions: {medical_conditions if medical_conditions else 'None'}

        Please provide general cautions and advice based on this information. For reported medical conditions, use FirecrawlTools to briefly research common implications and general advice (non-medical) associated with them. Explicitly state that this is not medical advice and recommend consulting a healthcare professional.
        """

        st.markdown("### Health Risk Assessment and General Advice")
        with st.spinner("Generating health assessment..."):
            agent_response_health = agent.run(health_assessment_prompt)
            st.write(agent_response_health)

        # Construct prompt for fitness plan generation
        fitness_plan_prompt = f"""Develop a detailed fitness plan tailored to the user's information:
        - Age: {age} years
        - Gender: {gender}
        - Height: {height} cm
        - Weight: {weight} kg
        - BMI: {bmi:.2f}
        - Fitness Goals: {', '.join(fitness_goals)}
        - Preferred Journey: {', '.join(preferred_journey)}
        - Medical Conditions: {medical_conditions if medical_conditions else 'None'}

        For each exercise in the plan, you MUST include:
        1. A brief description.
        2. Pros and Cons of the exercise.
        3. A relevant image URL (use FirecrawlTools to find an image, for example, by searching '{{exercise_name}} exercise image').
        4. A YouTube link for a demo session (use FirecrawlTools to find a YouTube video, for example, by searching '{{exercise_name}} exercise tutorial YouTube').

        Please explicitly state at the beginning and end of the plan that this is general advice and not a substitute for professional medical or fitness consultation, and users should consult a healthcare professional before starting any new fitness regimen.
        """

        st.markdown("### Personalized Fitness Plan")
        with st.spinner("Generating personalized fitness plan..."):
            agent_response_fitness_plan = agent.run(fitness_plan_prompt)
            st.write(agent_response_fitness_plan)

        # Construct prompt for diet chart generation
        diet_chart_prompt = f"""Create a personalized diet chart complementing the user's fitness plan and dietary preferences. Use the following user information:
        - Age: {age} years
        - Gender: {gender}
        - Height: {height} cm
        - Weight: {weight} kg
        - BMI: {bmi:.2f}
        - Fitness Goals: {', '.join(fitness_goals)}
        - Dietary Preferences: {', '.join(dietary_preferences)}
        - Medical Conditions: {medical_conditions if medical_conditions else 'None'}

        You MUST include:
        1. Daily calorie estimates, calculated using E2BTools based on the provided user data (age, gender, height, weight, fitness goals).
        2. A detailed macronutrient breakdown (e.g., protein, carbohydrates, fats) in grams and percentages for the estimated daily calories.
        3. Specific meal suggestions (breakfast, lunch, dinner, snacks) for at least 3-5 days, taking into account dietary preferences and fitness goals.
        4. Pros and Cons for the suggested overall diet approach.

        Please explicitly state at the beginning and end of the diet chart that this is general nutritional advice and not a substitute for professional medical or dietary consultation, and users should consult a healthcare professional or registered dietitian before making significant dietary changes.
        """

        st.markdown("### Personalized Diet Chart")
        with st.spinner("Generating personalized diet chart..."):
            agent_response_diet_chart = agent.run(diet_chart_prompt)
            st.write(agent_response_diet_chart)

        st.markdown("### Your Comprehensive Health and Fitness Journey")
        st.info("This comprehensive plan is designed to kickstart your personalized health and fitness journey. Remember, while this plan is tailored to your input, it serves as general guidance. Always consult with a healthcare professional or certified fitness expert before beginning any new diet or exercise regimen, especially if you have existing medical conditions. Your safety and well-being are paramount!")

        st.write("API keys are received and agent initialized.")

    except Exception as e:
        st.error(f"Error initializing agent or generating plan: {e}")

print("Streamlit UI file updated with final comprehensive statement: fitness_planner_app.py")
