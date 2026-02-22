import streamlit as st
import datetime

st.set_page_config(page_title="Traveling Partner Agent", layout="centered")

st.title("🌍 Traveling Partner Agent")

st.markdown("### Plan your perfect trip with AI assistance!")

with st.form("travel_plan_form"):
    st.subheader("Travel Details")
    destination = st.text_input("Destination", help="e.g., Paris, Japan, Rocky Mountains National Park")

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", datetime.date.today())
    with col2:
        end_date = st.date_input("End Date", datetime.date.today() + datetime.timedelta(days=7))

    num_travelers = st.number_input("Number of Travelers", min_value=1, value=1)
    budget = st.text_input("Budget (e.g., 5000 USD, 1000 EUR)", help="Enter your total budget for the trip.")

    transport_options = ["Flights", "Trains", "Rental Car", "Bus", "Cruise", "Motorcycle", "Bicycle", "Walking"]
    preferred_transport = st.multiselect("Preferred Transport Types", transport_options, default=["Flights"])

    accommodation_options = ["Hotel", "Airbnb", "Hostel", "Luxury Resort", "Budget Hotel", "Camping"]
    accommodation_preference = st.multiselect("Accommodation Preferences", accommodation_options, default=["Hotel"])

    specific_interests = st.text_area("Specific Interests or Activities", help="e.g., hiking, historical sites, food tours, art museums, beach relaxation")

    st.subheader("API Keys")
    groq_api_key = st.text_input("Groq/OpenAI API Key", type='password', help="Enter your API key for Groq or OpenAI models.")
    firecrawl_api_key = st.text_input("Firecrawl API Key", type='password', help="Enter your Firecrawl API key for web scraping.")
    e2b_api_key = st.text_input("E2B API Key", type='password', help="Enter your E2B API key for code interpreter.")

    submitted = st.form_submit_button("Generate Travel Plan")

    if submitted:
        # Store inputs in session state or process them here
        st.session_state.destination = destination
        st.session_state.start_date = start_date
        st.session_state.end_date = end_date
        st.session_state.num_travelers = num_travelers
        st.session_state.budget = budget
        st.session_state.preferred_transport = preferred_transport
        st.session_state.accommodation_preference = accommodation_preference
        st.session_state.specific_interests = specific_interests
        st.session_state.groq_api_key = groq_api_key
        st.session_state.firecrawl_api_key = firecrawl_api_key
        st.session_state.e2b_api_key = e2b_api_key

        st.success("Travel plan details submitted! Now generating your plan...")
        # Placeholder for triggering the next step in the agent workflow
        # For now, just show the submitted message.
        # In a real scenario, this would trigger an agent call.
