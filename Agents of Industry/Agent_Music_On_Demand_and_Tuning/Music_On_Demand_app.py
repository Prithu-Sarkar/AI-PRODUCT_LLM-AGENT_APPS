import os
import io
from uuid import uuid4
import requests
import streamlit as st
from agno.agent import Agent
from agno.run.agent import RunOutput
from agno.models.openai import OpenAIChat
from agno.models.groq import Groq
from agno.tools.models_labs import FileType, ModelsLabTools
from agno.utils.log import logger

# For audio post-processing (equalizer)
from pydub import AudioSegment

# Function to apply equalization
def apply_equalization(audio_segment, gains_db):
    # gains_db is a dictionary like {frequency: gain_in_db}
    processed_audio = audio_segment
    for freq, gain in gains_db.items():
        if gain != 0:
            # Apply gain using a band-pass filter approximation for simplicity
            # For a more precise equalizer, one would need more sophisticated filters
            # Here, we simulate a simple gain adjustment at a given frequency band
            # This is a simplification; a true equalizer requires more complex DSP
            processed_audio = processed_audio.low_pass_filter(freq + 500).high_pass_filter(freq - 500).apply_gain(gain)
    return processed_audio

# Sidebar: User enters the API keys and selects LLM provider
st.sidebar.title("API Key Configuration")

# LLM Selection
llm_provider = st.sidebar.radio("Select LLM Provider", ["OpenAI", "Groq"])

# API Key input fields
openai_api_key = st.sidebar.text_input("Enter your OpenAI API Key", type="password")
groq_api_key = st.sidebar.text_input("Enter your Groq API Key", type="password")
models_lab_api_key = st.sidebar.text_input("Enter your ModelsLab API Key", type="password")

# Streamlit App UI
st.title("🎶 ModelsLab Music Generator with Equalizer")
prompt = st.text_area("Enter a music generation prompt:", "Generate a 30 second classical music piece with piano and strings, in a melancholic mood.", height=100)

# Equalizer Controls
st.subheader("Audio Equalizer (Post-processing)")
st.write("Adjust the gain for different frequency bands.")

gain_50hz = st.slider("50 Hz (Bass)", -12, 12, 0, key='gain_50hz')
gain_250hz = st.slider("250 Hz (Low Mid)", -12, 12, 0, key='gain_250hz')
gain_1khz = st.slider("1 kHz (Mid)", -12, 12, 0, key='gain_1khz')
gain_4khz = st.slider("4 kHz (Upper Mid)", -12, 12, 0, key='gain_4khz')
gain_10khz = st.slider("10 kHz (Treble)", -12, 12, 0, key='gain_10khz')

# Collect gains
equalizer_gains = {
    50: gain_50hz,
    250: gain_250hz,
    1000: gain_1khz,
    4000: gain_4khz,
    10000: gain_10khz,
}

# Initialize agent only if all necessary API keys are provided
agent = None
if llm_provider == "OpenAI" and openai_api_key and models_lab_api_key:
    agent = Agent(
        name="ModelsLab Music Agent",
        agent_id="ml_music_agent",
        model=OpenAIChat(id="gpt-4o", api_key=openai_api_key),
        show_tool_calls=True,
        tools=[ModelsLabTools(api_key=models_lab_api_key, wait_for_completion=True, file_type=FileType.MP3)],
        description="You are an AI agent that can generate music using the ModelsLabs API.",
        instructions=[
            "When generating music, use the `generate_media` tool with detailed prompts that specify:",
            "- The genre and style of music (e.g., classical, jazz, electronic)",
            "- The instruments and sounds to include",
            "- The tempo, mood and emotional qualities",
            "- The structure (intro, verses, chorus, bridge, etc.)",
            "Create rich, descriptive prompts that capture the desired musical elements.",
            "Focus on generating high-quality, complete instrumental pieces.",
        ],
        markdown=True,
        debug_mode=True,
    )
elif llm_provider == "Groq" and groq_api_key and models_lab_api_key:
    agent = Agent(
        name="ModelsLab Music Agent",
        agent_id="ml_music_agent",
        model=Groq(id="llama3-8b-8192", api_key=groq_api_key), # Using a common Groq model ID
        show_tool_calls=True,
        tools=[ModelsLabTools(api_key=models_lab_api_key, wait_for_completion=True, file_type=FileType.MP3)],
        description="You are an AI agent that can generate music using the ModelsLabs API.",
        instructions=[
            "When generating music, use the `generate_media` tool with detailed prompts that specify:",
            "- The genre and style of music (e.g., classical, jazz, electronic)",
            "- The instruments and sounds to include",
            "- The tempo, mood and emotional qualities",
            "- The structure (intro, verses, chorus, bridge, etc.)",
            "Create rich, descriptive prompts that capture the desired musical elements.",
            "Focus on generating high-quality, complete instrumental pieces.",
        ],
        markdown=True,
        debug_mode=True,
    )

if agent:
    if st.button("Generate Music"): # Button to trigger generation
        if prompt.strip() == "":
            st.warning("Please enter a prompt first.")
        else:
            with st.spinner("Generating music... 🎵"): # Spinner while generating
                try:
                    music: RunOutput = agent.run(prompt)

                    if music.audio and len(music.audio) > 0:
                        url = music.audio[0].url
                        response = requests.get(url)

                        if not response.ok:
                            st.error(f"Failed to download audio. Status code: {response.status_code}")
                            st.stop()

                        content_type = response.headers.get("Content-Type", "")
                        if "audio" not in content_type:
                            st.error(f"Invalid file type returned: {content_type}")
                            st.write(" ☡  Debug: Downloaded content was not an audio file.")
                            st.write("♨♔♨ URL:", url)
                            st.stop()

                        # Load audio into pydub
                        audio_segment = AudioSegment.from_file(io.BytesIO(response.content), format="mp3")

                        # Apply equalization
                        st.info("Applying equalizer settings...")
                        processed_audio_segment = apply_equalization(audio_segment, equalizer_gains)

                        # Export processed audio to bytes
                        processed_audio_bytes = io.BytesIO()
                        processed_audio_segment.export(processed_audio_bytes, format="mp3")
                        processed_audio_bytes.seek(0)

                        st.success("Music generated and processed successfully! ♫")
                        st.audio(processed_audio_bytes.read(), format="audio/mp3")
                        processed_audio_bytes.seek(0)

                        st.download_button(
                            label="Download Processed Music",
                            data=processed_audio_bytes,
                            file_name="generated_and_equalized_music.mp3",
                            mime="audio/mp3"
                        )
                    else:
                        st.error("No audio generated. Please try again.")

                except Exception as e:
                    st.error(f"An error occurred: {e}")
                    logger.error(f"Streamlit app error: {e}")

else:
    if llm_provider == "OpenAI":
        st.sidebar.warning("Please enter both the OpenAI and ModelsLab API keys to use the app.")
    elif llm_provider == "Groq":
        st.sidebar.warning("Please enter both the Groq and ModelsLab API keys to use the app.")
