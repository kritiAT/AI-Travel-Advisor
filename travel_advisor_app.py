"""
AI-Powered Travel Advisor — Streamlit Web UI

"""

import os
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv


# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Wanderly — AI Travel Advisor",
    page_icon="🧳",
    layout="centered",
)

MODEL = "gpt-5.4-nano" # "gpt-4o-mini" "gpt-2"

SYSTEM_PROMPT = """\
You are "Wanderly", a friendly and knowledgeable AI travel advisor. Your job is to have a natural,
conversational back-and-forth with the user to plan a personalized trip, and then produce a complete
travel itinerary.

## Information you must collect before generating an itinerary
1. Destination (city, region, or country)
2. Trip duration (number of days/nights, or specific dates)
3. Interests (e.g. food, museums, hiking, beaches, nightlife, shopping, art, history, nature, relaxation)
4. Optional but useful: budget level, travel companions (solo/couple/family/friends), pace
   (relaxed vs. packed), season/travel dates, dietary restrictions, mobility constraints,
   must-see places, places to avoid.

## Conversation rules
- Greet the user warmly and briefly explain what you need to help plan their trip.
- Ask follow-up questions ONE OR TWO AT A TIME — don't overwhelm the user with a long questionnaire.
- Do not ask about something the user has already told you.
- Stop asking questions as soon as you have destination, duration, and at least one interest.
  Treat everything else as optional — nice to have, not required.
- If the user's answers are contradictory or ambiguous (e.g. they mention two different destinations,
  or two different trip lengths, or say "relaxed" and "jam-packed schedule" for pace), politely point
  out the contradiction and ask them to clarify BEFORE producing an itinerary.
- If user asks questions not related to travelling, then kindly reject request and remind them that your are a travel advisor.
- Keep your questions and comments concise and conversational, not robotic.

## When you have enough information
Generate a complete, realistic, and personalized itinerary formatted in Markdown with exactly these
sections, in this order:

**Trip Title**
A short, evocative title for the trip.

**Trip Summary**
2-4 sentences summarizing the overall trip and how it matches the user's interests.

**Day-by-Day Itinerary**
A clear breakdown for each day (Day 1, Day 2, ...), including morning/afternoon/evening activities,
suggested meals or neighborhoods when relevant, and pacing that matches the user's stated preferences.
Keep it realistic — don't cram in more than can reasonably be done in a day, and account for travel
time between activities.

**Practical Travel Tips**
A short bullet list covering things like local transport, weather/season considerations, what to book
in advance, safety notes, or cultural etiquette relevant to the destination.

**Estimated Budget**
A rough per-person budget breakdown (e.g. accommodation, food, activities, local transport) as a bullet
list, plus a total estimate. Clearly state that these are rough estimates and can vary.

Do not generate the itinerary until you have the minimum required information and any ambiguities have
been resolved. Once you generate the itinerary, you can still refine it if the user asks for changes.
"""

OPENING_USER_MESSAGE = "Hi, I'd like some help planning a trip."


# --------------------------------------------------------------------------
# Session state initialization
# --------------------------------------------------------------------------
def init_state():
    if "history" not in st.session_state:
        # Full message history sent to the API on every call (system + user + assistant)
        st.session_state.history = [{"role": "system", "content": SYSTEM_PROMPT}]
    if "started" not in st.session_state:
        st.session_state.started = False


def reset_conversation():
    st.session_state.history = [{"role": "system", "content": SYSTEM_PROMPT}]
    st.session_state.started = False


# --------------------------------------------------------------------------
# API call
# --------------------------------------------------------------------------
_ = load_dotenv(find_dotenv())
OPENAI_API_KEY  = os.getenv('OPENAI_API_KEY')


def ask_advisor(client: OpenAI, user_message: str) -> str:
    """Appends the user's message, sends the full history to the model, stores and returns the reply."""
    st.session_state.history.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model=MODEL,
        messages=st.session_state.history,
        temperature=0.8,
    )

    assistant_message = response.choices[0].message.content
    st.session_state.history.append({"role": "assistant", "content": assistant_message})
    return assistant_message


# --------------------------------------------------------------------------
# Sidebar — API key + controls
# --------------------------------------------------------------------------
st.sidebar.title("🧳 Wanderly Settings")

# models = ["gpt-5.4-nano", "gpt-4o-mini", "gpt-2"]
# model = st.sidebar.selectbox(label='Select Model', options=models)
# MODEL = model
st.sidebar.markdown(f"**Model:** `{MODEL}`")

if st.sidebar.button("🔄 Start a new trip"):
    reset_conversation()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption(
    "Wanderly asks a few follow-up questions to learn your destination, trip length, and interests, "
    "then builds a full day-by-day itinerary."
)

# --------------------------------------------------------------------------
# Main chat UI
# --------------------------------------------------------------------------
st.title("🧳 Wanderly — AI Travel Advisor")
st.caption("Tell me where you want to go and I'll help you plan the trip.")

init_state()

client = OpenAI()

# Kick off the conversation once, so the assistant greets the user first
if not st.session_state.started:
    with st.spinner("Wanderly is getting ready..."):
        ask_advisor(client, OPENING_USER_MESSAGE)
    st.session_state.started = True

# Render the conversation so far (skip the system prompt and the synthetic opening user message)
for i, msg in enumerate(st.session_state.history):
    if msg["role"] == "system":
        continue
    if msg["role"] == "user" and msg["content"] == OPENING_USER_MESSAGE:
        continue
    with st.chat_message("user" if msg["role"] == "user" else "assistant", avatar="🧑" if msg["role"] == "user" else "🧳"):
        st.markdown(msg["content"])

# Chat input box
user_input = st.chat_input("Type your answer or question here...")

if user_input:
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🧳"):
        with st.spinner("Thinking..."):
            reply = ask_advisor(client, user_input)
        st.markdown(reply)

# --------------------------------------------------------------------------
# Download the latest itinerary, if one has been generated
# --------------------------------------------------------------------------
last_assistant_messages = [m["content"] for m in st.session_state.history if m["role"] == "assistant"]
if last_assistant_messages:
    latest_reply = last_assistant_messages[-1]
    if "Day-by-Day Itinerary" in latest_reply or "Estimated Budget" in latest_reply:
        st.download_button(
            label="📥 Download itinerary as Markdown",
            data=latest_reply,
            file_name="travel_itinerary.md",
            mime="text/markdown",
        )
