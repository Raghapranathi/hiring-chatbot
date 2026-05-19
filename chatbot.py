"""
chatbot.py
----------
Core chatbot engine for the TalentScout Hiring Assistant.

Architecture:
  - HiringAssistant class manages the interview as a state machine
  - States: GREETING → COLLECTING_INFO → TECH_QUESTIONS → AWAITING_ANSWERS → WRAP_UP → ENDED
  - Tech stack parsing normalizes raw input into canonical domains via LLM
  - Experience tier (junior/mid/senior) gates question difficulty
  - LLM calls go to Groq (llama-3.1-8b-instant)
  - Context window: last 16 messages sent to LLM for coherent dialogue
  - Exit keywords trigger graceful session conclusion at any stage
"""

import os
import re
import json
from enum import Enum, auto
from typing import Optional, Tuple

from groq import Groq, AuthenticationError  # type: ignore
from dotenv import load_dotenv  # type: ignore

from data_handler import CandidateSession, save_session, decrypt_pii  # type: ignore
from sentiment import analyze_sentiment  # type: ignore
from prompts import (  # type: ignore
    SYSTEM_PROMPT,
    GREETING_MESSAGE,
    INFO_PROMPTS,
    TECH_STACK_PARSE_PROMPT,
    TECH_QUESTION_PROMPT,
    TECH_QA_SYSTEM_PROMPT,
    FALLBACK_PROMPT,
    CONTEXT_SYSTEM_PROMPT,
    WRAP_UP_MESSAGE,
    EARLY_EXIT_MESSAGE,
    EXIT_KEYWORDS,
)

# Load environment variables from .env file and override stale shell variables
load_dotenv(override=True)


# ---------------------------------------------------------------------------
# Interview State Machine
# ---------------------------------------------------------------------------

class InterviewState(Enum):
    """Represents the current phase of the screening interview."""
    GREETING = auto()         # Initial state — greeting shown
    COLLECTING_INFO = auto()  # Gathering the 7 required candidate fields
    TECH_QUESTIONS = auto()   # Tech questions have been generated & asked
    AWAITING_ANSWERS = auto() # Waiting for candidate to answer tech questions
    WRAP_UP = auto()          # Wrapping up the conversation
    ENDED = auto()            # Session has ended


# Ordered list of info fields to collect
INFO_FIELDS_ORDER = [
    "full_name",
    "email",
    "phone",
    "years_of_experience",
    "desired_position",
    "current_location",
    "tech_stack",
]

# Friendly display names for sidebar
FIELD_DISPLAY_NAMES = {
    "full_name": "Full Name",
    "email": "Email Address",
    "phone": "Phone Number",
    "years_of_experience": "Years of Experience",
    "desired_position": "Desired Position",
    "current_location": "Current Location",
    "tech_stack": "Tech Stack",
}

# Minimum recognisable tech / language patterns (used for tech_stack validation)
_TECH_KEYWORDS = re.compile(
    r"\b(python|java|javascript|typescript|go|golang|rust|ruby|php|swift|kotlin|"
    r"react|angular|vue|next|node|express|django|flask|fastapi|spring|rails|laravel|"
    r"sql|mysql|postgres|postgresql|mongodb|redis|sqlite|cassandra|dynamodb|"
    r"docker|kubernetes|k8s|aws|azure|gcp|terraform|ansible|jenkins|ci/cd|"
    r"html|css|sass|tailwind|bootstrap|flutter|android|ios|"
    r"pandas|numpy|tensorflow|pytorch|sklearn|spark|kafka|"
    r"git|linux|bash|powershell|rest|graphql|grpc|"
    r"c\+\+|c#|\.net|dotnet|scala|elixir|haskell|dart)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# HiringAssistant — Main chatbot class
# ---------------------------------------------------------------------------

class HiringAssistant:
    """
    Manages the full lifecycle of a candidate screening interview.

    Attributes:
        session (CandidateSession): Holds all collected candidate data.
        state (InterviewState): Current phase of the interview.
        conversation_history (list): Full message history for context.
        current_field_index (int): Tracks which info field is being collected.
        client: Groq API client instance.
        model_name (str): The Groq model name to use.
        last_question (str): The most recent question asked (for fallback use).
        candidate_sentiment (str): Running sentiment label from the latest input.
        experience_tier (str): 'junior' | 'mid' | 'senior' — derived from years_of_experience.
    """

    def __init__(self):
        """Initialize the HiringAssistant with a new session and Groq model."""
        self.session = CandidateSession()
        self.state = InterviewState.GREETING
        self.conversation_history = []   # List of {"role": str, "content": str}
        self.current_field_index = 0     # Points to INFO_FIELDS_ORDER
        self.last_question = ""
        self.candidate_sentiment = "neutral"
        self.experience_tier = "mid"     # Default until years_of_experience is known
        self.client, self.model_name = self._init_model()

    def _init_model(self):
        """Initialize and return the Groq client and model name."""
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Please create a .env file with your API key. "
                "Get a free key at: https://console.groq.com/keys"
            )
        client = Groq(api_key=api_key)
        return client, "llama-3.1-8b-instant"

    # -----------------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------------

    def get_greeting(self) -> str:
        """Return a dynamically generated initial greeting and set state to COLLECTING_INFO."""
        self.state = InterviewState.COLLECTING_INFO
        prompt = (
            "Warmly greet the candidate to the TalentScout AI Hiring Assistant. "
            "Briefly explain the screening process takes about 5 minutes. "
            "Then politely ask for their Full Name to begin. "
            "Keep it to 3 sentences max — welcoming but professional."
        )
        greeting = self._call_llm_raw(prompt)
        self._add_to_history("assistant", greeting)
        self.last_question = greeting
        return greeting

    def get_response(self, user_input: str) -> Tuple[str, bool]:
        """
        Process user input and return the assistant's response.

        Args:
            user_input: The raw text input from the candidate.

        Returns:
            Tuple of (response_text, is_ended) where is_ended signals
            if the conversation has concluded.
        """
        if self.state == InterviewState.ENDED:
            return ("This screening session has ended. Please refresh to start a new session.", True)

        # Increment conversation turns
        self.session.conversation_turns += 1
        self._add_to_history("user", user_input)

        # Update running sentiment from latest input
        sentiment_label, _ = analyze_sentiment(user_input)
        self.candidate_sentiment = sentiment_label

        # Check for exit keyword first
        if self._is_exit_keyword(user_input):
            return self._handle_exit()

        # Route to appropriate handler based on current state
        if self.state == InterviewState.COLLECTING_INFO:
            response = self._handle_info_collection(user_input)
        elif self.state == InterviewState.TECH_QUESTIONS:
            response = self._handle_tech_questions_phase(user_input)
        elif self.state == InterviewState.AWAITING_ANSWERS:
            response = self._handle_tech_answers(user_input)
        elif self.state == InterviewState.WRAP_UP:
            response = self._handle_wrap_up()
        else:
            response = self._get_fallback_response(user_input)

        self._add_to_history("assistant", response)
        is_ended = self.state == InterviewState.ENDED
        return (response, is_ended)

    # -----------------------------------------------------------------------
    # State handlers
    # -----------------------------------------------------------------------

    def _handle_info_collection(self, user_input: str) -> str:
        """
        Process user input as a response to the current info-gathering question.
        Validates input, stores the answer, and asks the next question.
        """
        if self.current_field_index >= len(INFO_FIELDS_ORDER):
            return self._transition_to_tech_questions()

        current_field = INFO_FIELDS_ORDER[self.current_field_index]

        # Validate the input for the current field
        validation_error = self._validate_field(current_field, user_input)
        if validation_error:
            rephrase_prompt = (
                f"The candidate gave invalid input for '{FIELD_DISPLAY_NAMES.get(current_field, current_field)}'. "
                f"The validation error is: '{validation_error}'. "
                "Politely and conversationally inform them of the issue and ask them to try again. "
                "Keep it under 40 words."
            )
            return self._call_llm_raw(rephrase_prompt)

        # Store the validated value (encrypt PII where required)
        self._store_field(current_field, user_input.strip())
        self.current_field_index += 1

        # Derive experience tier as soon as years_of_experience is collected
        if current_field == "years_of_experience":
            self.experience_tier = self._get_experience_tier(user_input)

        # Check if all info has been collected
        if self.current_field_index >= len(INFO_FIELDS_ORDER):
            return self._transition_to_tech_questions()

        # Ask the next question using LLM
        return self._ask_next_info_question(user_input)

    def _handle_tech_questions_phase(self, user_input: str) -> str:
        """
        Generate technical questions based on the parsed tech stack + experience tier.
        This state is entered right after tech stack is collected.
        """
        tech_stack = self.session.tech_stack or "general programming"
        questions = self._generate_tech_questions(tech_stack)
        self.session.technical_questions = [questions]
        self.state = InterviewState.AWAITING_ANSWERS
        return questions

    def _handle_tech_answers(self, user_input: str) -> str:
        """
        Acknowledge candidate's answers to technical questions and wrap up.
        """
        self.session.candidate_answers.append(user_input)

        prompt = TECH_QA_SYSTEM_PROMPT.format(
            tech_stack=self.session.tech_stack or "your tech stack",
            answer=str(user_input)[:500],  # type: ignore[index]
        )
        acknowledgement = self._call_llm(prompt)

        self.state = InterviewState.WRAP_UP
        return acknowledgement + "\n\n" + self._build_wrap_up_message()

    def _handle_wrap_up(self) -> str:
        """Handle any messages after the wrap-up has been shown."""
        self.state = InterviewState.ENDED
        save_session(self.session)
        return "Your session has been saved. Thank you and good luck! 🌟"

    def _handle_exit(self) -> Tuple[str, bool]:
        """Handle an exit keyword — save session and end gracefully."""
        self.state = InterviewState.ENDED
        self.session.completed = self.session.is_info_complete()
        save_session(self.session)

        if self.session.is_info_complete():
            msg = self._build_wrap_up_message()
        else:
            msg = EARLY_EXIT_MESSAGE

        self._add_to_history("assistant", msg)
        return (msg, True)

    # -----------------------------------------------------------------------
    # Tech stack intelligence
    # -----------------------------------------------------------------------

    def _get_experience_tier(self, years_raw: str) -> str:
        """
        Map the candidate's raw years_of_experience string to a tier label.
        Returns 'junior', 'mid', or 'senior'.
        """
        text = years_raw.lower().strip()

        # Extract leading digit
        nums = re.findall(r"\d+", text)
        if nums:
            years = int(nums[0])
            if years <= 2:
                return "junior"
            elif years <= 5:
                return "mid"
            else:
                return "senior"

        # Keyword matching
        if any(kw in text for kw in ["fresher", "no experience", "intern", "0", "less than"]):
            return "junior"
        if any(kw in text for kw in ["senior", "lead", "principal", "architect", "10+", "7+", "8+", "9+"]):
            return "senior"
        return "mid"  # safe default

    def _parse_tech_stack(self, raw_stack: str) -> dict:
        """
        Use the LLM to normalise and classify the candidate's raw tech stack
        into a structured domain → [technology] mapping.
        Returns a dict; falls back to empty dict on failure.
        """
        prompt = TECH_STACK_PARSE_PROMPT.format(raw_stack=raw_stack)
        try:
            raw_response = self._call_llm_raw(prompt)
            # Extract JSON from anywhere in the response
            json_match = re.search(r"\{.*\}", raw_response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                return {k: v for k, v in parsed.items() if isinstance(v, list) and v}
        except Exception:
            pass
        return {}

    def _generate_tech_questions(self, tech_stack: str) -> str:
        """
        Call the LLM to generate 3-5 tiered technical questions for the given tech stack.

        Args:
            tech_stack: Comma-separated list of technologies.

        Returns:
            Formatted string of technical questions.
        """
        # Parse and store structured stack on the session (enriches sidebar tags)
        if not self.session.parsed_tech_stack:
            self.session.parsed_tech_stack = self._parse_tech_stack(tech_stack)

        prompt = TECH_QUESTION_PROMPT.format(
            tech_stack=tech_stack,
            experience_tier=self.experience_tier,
            desired_role=self.session.desired_position or "software engineer",
        )
        try:
            response = self._call_llm_raw(prompt)
            return response
        except Exception:
            return self._get_fallback_tech_questions(tech_stack)

    def _get_fallback_tech_questions(self, tech_stack: str) -> str:
        """Return generic fallback questions if LLM tech question generation fails."""
        first_tech = tech_stack.split(",")[0].strip() if "," in tech_stack else tech_stack.strip()
        tier_note = {
            "junior": "Focus on core concepts and practical usage.",
            "mid": "Include design trade-offs and cross-component integration.",
            "senior": "Include architecture, scalability, and team considerations.",
        }.get(self.experience_tier, "")

        return (
            f"Here are some technical questions based on your stack (**{tech_stack}**): {tier_note}\n\n"
            f"1. [Practical] Can you describe a challenging technical problem you solved recently and how you approached it?\n"
            f"2. [Conceptual] How do you ensure code quality and maintainability in your projects?\n"
            f"3. [Practical] Walk me through how you would debug a performance issue in a {first_tech} application.\n"
            f"4. [Architecture] How do you decide when to introduce a new technology or framework into your stack?\n"
            f"5. [Practical] Describe a project where you used {first_tech} — what was your role and the biggest technical challenge?\n\n"
            "Please answer as many as you can. Take your time! 💡"
        )

    # -----------------------------------------------------------------------
    # Info question helpers
    # -----------------------------------------------------------------------

    def _ask_next_info_question(self, previous_answer: str = "") -> str:
        """Return dynamically generated next info-gathering question."""
        if self.current_field_index >= len(INFO_FIELDS_ORDER):
            return self._transition_to_tech_questions()

        field = INFO_FIELDS_ORDER[self.current_field_index]
        display_name = FIELD_DISPLAY_NAMES.get(field, field)

        # Include personalization context
        name_hint = f"Their name is {self.session.full_name}. " if self.session.full_name else ""
        prompt = (
            f"{name_hint}"
            f"The candidate just answered: '{previous_answer[:150]}'.\n"  # type: ignore[index]
            f"Acknowledge their reply naturally and warmly (1 sentence), "
            f"then politely ask ONLY for their '{display_name}'. "
            f"Do not request any other information. "
            f"Keep the response under 40 words and human-like."
        )
        question = self._call_llm(prompt)
        self.last_question = question
        return question

    def _store_field(self, field: str, value: str):
        """
        Map a field name to the corresponding CandidateSession attribute.
        Encrypts PII fields (email, phone) before storing.
        """
        from data_handler import encrypt_pii  # type: ignore

        pii_fields = {"email", "phone"}
        field_map = {
            "full_name": "full_name",
            "email": "email",
            "phone": "phone",
            "years_of_experience": "years_of_experience",
            "desired_position": "desired_position",
            "current_location": "current_location",
            "tech_stack": "tech_stack",
        }
        attr = field_map.get(field)
        if attr:
            store_value = encrypt_pii(value) if field in pii_fields else value
            setattr(self.session, attr, store_value)

    def _validate_field(self, field: str, value: str) -> Optional[str]:
        """
        Validate field input. Returns an error string if invalid, else None.
        """
        value = value.strip()

        if not value:
            return f"It seems like you didn't enter anything. Could you please provide your {FIELD_DISPLAY_NAMES.get(field, field)}?"

        if len(value) < 2:
            return "That seems too short. Could you please provide a bit more detail?"

        if field == "email":
            if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", value):
                return (
                    "That doesn't look like a valid email address. "
                    "Please provide a valid email (e.g. john@example.com)."
                )

        if field == "phone":
            digits = re.sub(r"\D", "", value)
            if len(digits) < 7:
                return (
                    "That doesn't look like a valid phone number. "
                    "Please provide a number with at least 7 digits (e.g. +91 9876543210)."
                )

        if field == "tech_stack":
            # Must contain at least one recognisable technology keyword
            if not _TECH_KEYWORDS.search(value):
                return (
                    "Could you be more specific about your technologies? "
                    "Please list the actual programming languages, frameworks, or tools you work with "
                    "(e.g. Python, React, PostgreSQL)."
                )

        return None  # Validation passed

    def _transition_to_tech_questions(self) -> str:
        """
        Transition from info collection to tech question generation.
        Returns the intro + generated technical questions.
        """
        self.state = InterviewState.TECH_QUESTIONS
        tech_stack = self.session.tech_stack or "general programming"

        questions = self._generate_tech_questions(tech_stack)
        self.session.technical_questions = [questions]
        self.state = InterviewState.AWAITING_ANSWERS

        name = self.session.full_name or "there"
        tier_label = {"junior": "entry-level", "mid": "intermediate", "senior": "senior"}.get(
            self.experience_tier, "tailored"
        )
        intro = (
            f"Excellent! I have everything I need, **{name}**! 🎉\n\n"
            f"Now let's move on to the **technical assessment**. "
            f"Based on your experience, I've prepared some {tier_label}-level questions "
            f"across your stack:\n\n"
        )
        return intro + questions

    # -----------------------------------------------------------------------
    # LLM communication
    # -----------------------------------------------------------------------

    def _call_llm(self, prompt: str) -> str:
        """
        Send a prompt to Groq with conversation history + sentiment context.
        """
        try:
            sentiment_note = ""
            if self.candidate_sentiment == "negative":
                sentiment_note = (
                    "\n\n[SYSTEM NOTE: The candidate appears stressed or frustrated. "
                    "Be extra warm, encouraging, and reassuring before proceeding.]"
                )
            elif self.candidate_sentiment == "positive":
                sentiment_note = (
                    "\n\n[SYSTEM NOTE: The candidate seems enthusiastic. "
                    "Match their energy with a friendly, upbeat tone.]"
                )

            messages: list[dict[str, str]] = [
                {"role": "system", "content": SYSTEM_PROMPT + sentiment_note}
            ]

            # Add recent history (last 16 messages)
            history_len = len(self.conversation_history)
            start_idx = max(0, history_len - 16)
            for msg in self.conversation_history[start_idx:]:  # type: ignore[index]
                messages.append({"role": msg["role"], "content": msg["content"]})

            messages.append({"role": "user", "content": prompt})

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.7,
                max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except AuthenticationError as e:
            raise ValueError(
                "Groq authentication failed: invalid or expired API key. "
                "Please update GROQ_API_KEY in your .env and restart the app."
            ) from e
        except Exception as e:
            return self._get_fallback_response_text(str(e))

    def _call_llm_raw(self, prompt: str) -> str:
        """
        Send a raw prompt to Groq without injecting conversation history.
        Used for structured tasks like tech question generation and stack parsing.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.7,
                max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except AuthenticationError as e:
            raise ValueError(
                "Groq authentication failed: invalid or expired API key. "
                "Please update GROQ_API_KEY in your .env and restart the app."
            ) from e

    # -----------------------------------------------------------------------
    # Fallback handling
    # -----------------------------------------------------------------------

    def _get_fallback_response(self, user_input: str) -> str:
        """Generate a fallback response for unexpected or off-topic input."""
        prompt = FALLBACK_PROMPT.format(
            user_input=str(user_input)[:200],  # type: ignore[index]
            stage=self.state.name,
            last_question=self.last_question,
        )
        try:
            return self._call_llm_raw(prompt)
        except Exception:
            return self._get_fallback_response_text()

    def _get_fallback_response_text(self, error: str = "") -> str:
        """Return a static fallback string if LLM is unavailable."""
        return (
            "I'm sorry, I didn't quite understand that. 🤔 "
            "Let's get back to your screening interview. "
            f"{self.last_question}"
        )

    # -----------------------------------------------------------------------
    # Wrap-up
    # -----------------------------------------------------------------------

    def _build_wrap_up_message(self) -> str:
        """Build the formatted wrap-up message using collected session data."""
        self.session.completed = True
        save_session(self.session)
        self.state = InterviewState.ENDED

        # Decrypt PII for the candidate-facing summary
        raw_email = decrypt_pii(self.session.email) if self.session.email else "Not provided"
        raw_phone = decrypt_pii(self.session.phone) if self.session.phone else "Not provided"

        msg = WRAP_UP_MESSAGE.format(
            name=self.session.full_name or "Candidate",
            email=raw_email,
            phone=raw_phone,
            experience=self.session.years_of_experience or "Not provided",
            desired_position=self.session.desired_position or "Not provided",
            location=self.session.current_location or "Not provided",
            tech_stack=self.session.tech_stack or "Not provided",
        )
        return msg

    # -----------------------------------------------------------------------
    # Utility helpers
    # -----------------------------------------------------------------------

    def _is_exit_keyword(self, text: str) -> bool:
        """Check if the input contains an exit keyword."""
        lower = text.lower().strip()
        return lower in EXIT_KEYWORDS or any(kw in lower.split() for kw in EXIT_KEYWORDS)

    def _add_to_history(self, role: str, content: str):
        """Append a message to the conversation history."""
        self.conversation_history.append({"role": role, "content": content})

    def _format_history_for_prompt(self, last_n: int = 8) -> str:
        """
        Format the last N turns of conversation history as a readable string
        to inject into LLM prompts for context continuity.
        """
        history_len = len(self.conversation_history)
        start_idx = max(0, history_len - last_n * 2)
        recent = self.conversation_history[start_idx:]  # type: ignore[index]

        lines = []
        for msg in recent:
            role_label = "Candidate" if msg["role"] == "user" else "TalentBot"
            content_str = str(msg["content"])[:300]  # type: ignore[index]
            lines.append(f"{role_label}: {content_str}")
        return "\n".join(lines)

    def get_current_field_name(self) -> Optional[str]:
        """Return the display name of the field currently being collected."""
        if self.current_field_index < len(INFO_FIELDS_ORDER):
            field = INFO_FIELDS_ORDER[self.current_field_index]
            return FIELD_DISPLAY_NAMES.get(field, field)
        return None

    def get_session(self) -> CandidateSession:
        """Return the current candidate session object."""
        return self.session

    def get_state(self) -> InterviewState:
        """Return the current interview state."""
        return self.state

    def get_experience_tier(self) -> str:
        """Return the derived experience tier label."""
        return self.experience_tier
