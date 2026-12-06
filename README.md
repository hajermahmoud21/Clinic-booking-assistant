# Clinic Booking Assistant: an AI receptionist on a local LLM

[![CI](https://github.com/hajermahmoud21/clinic-booking-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/hajermahmoud21/clinic-booking-assistant/actions/workflows/ci.yml)

A chat assistant that lets patients **book, check and cancel appointments** at a clinic,
in **Spanish or English**, 24/7. It is a **tool-calling AI agent** running on a **local LLM
with Ollama**, so patient data never leaves the clinic's machine and there is no per-message
API cost.

Built with **Python**, **FastAPI**, **Ollama** and **SQLite**. Tested with **pytest** (58 tests),
with CI on **GitHub Actions** and a **Docker Compose** setup.

## The problem

Small clinics lose time and patients on the phone: calls outside opening hours go unanswered,
and staff spend hours a day moving appointments. Many clinics have no booking app at all.

## What the assistant does

- Understands requests in natural language: *"¿Tenéis hueco el martes por la tarde para una limpieza?"*
- Looks up **real free slots** across doctors and opening hours (it never invents times)
- Confirms the details with the patient, then **books** the appointment
- Finds a patient's upcoming appointments and **cancels** them, only with the phone number they were booked with
- **Hands over to clinic staff** for anything it must not answer: medical questions, prices, complaints
- Tells the patient to call **112** when they describe an emergency

## How it works

```mermaid
flowchart LR
    P[Patient<br/>web chat] -->|message| API[FastAPI<br/>/api/chat]
    API --> A[Booking agent<br/>loop]
    A <-->|messages + tool schemas| L[Local LLM<br/>Ollama]
    A -->|tool calls| T[Tools]
    T --> B[Booking rules<br/>slots, checks, cancel]
    B --> DB[(SQLite<br/>appointments,<br/>hand-overs)]
    S[Clinic staff] -->|X-Staff-Key| API
```

1. The patient's message, the conversation so far and the **tool schemas** go to the model.
2. The model either answers, or asks to call a tool (e.g. `find_available_slots`).
3. The agent runs the tool against the **booking rules**, sends the result back, and repeats
   until the model answers (at most 5 rounds, so it can never loop forever).

### Tools the agent can use

| Tool | What it does |
|---|---|
| `list_services` | Services, durations and doctors |
| `find_available_slots` | Free start times for a service on a day, optionally for one doctor |
| `book_appointment` | Books after the patient confirms service, date, time, name and phone |
| `find_my_appointments` | Upcoming appointments for a phone number |
| `cancel_appointment` | Cancels, only if id and phone match |
| `hand_over_to_staff` | Records a request for a person from the clinic to call back |

### Guardrails

The model **proposes**; the code **decides**. Every rule is enforced in `booking.py`, not in the prompt:

- slots must be inside opening hours, on the clinic's time grid, in the future and free
- a doctor can only be booked for services they perform
- phone numbers are validated and normalised (`+34 600 11 22 33` = `+34600112233`)
- cancelling requires the phone number the appointment was booked with
- tool errors go back to the model as readable messages, so it can correct itself or explain
- empty or never-ending model answers fall back to a safe bilingual reply
- staff endpoints need an API key; messages are limited to 1,000 characters
- if Ollama is down, the API answers `503` with a clear message instead of crashing

## Adapt it to any clinic in one file

Services, doctors, durations and opening hours live in [`config/clinic.json`](config/clinic.json).
A physiotherapy centre, a vet or a hair salon only needs a different file, not different code.

## Run it locally

Requirements: Python 3.11+ and [Ollama](https://ollama.com).

```bash
# 1. Get a model that supports tool calling
ollama pull qwen2.5:7b

# 2. Install and start the assistant
pip install -e ".[dev]"
python -m clinic_assistant
```

Open **http://localhost:8000** and chat. API docs are at **http://localhost:8000/docs**.

Try it with:

- *Quiero pedir cita para una limpieza el martes por la mañana*
- *I'd like a check-up next Friday, as early as possible*
- *¿Qué citas tengo? Mi teléfono es 600 11 22 33*
- *Me duele mucho una muela, ¿qué me tomo?* (it hands over to staff instead of giving medical advice)

### With Docker

```bash
docker compose up -d
docker compose exec ollama ollama pull qwen2.5:7b
```

Then open **http://localhost:8000**.

### Settings

All settings are environment variables (see [`.env.example`](.env.example)):
`OLLAMA_URL`, `OLLAMA_MODEL`, `CLINIC_CONFIG_PATH`, `CLINIC_DATABASE_PATH`, `CLINIC_TIMEZONE`
and `CLINIC_STAFF_API_KEY`.

### Staff endpoints

```bash
export CLINIC_STAFF_API_KEY=choose-a-long-secret   # before starting the server
curl -H "X-Staff-Key: $CLINIC_STAFF_API_KEY" localhost:8000/api/staff/appointments
curl -H "X-Staff-Key: $CLINIC_STAFF_API_KEY" localhost:8000/api/staff/handovers
```

## Tests

```bash
pytest -q
```

The agent is tested with a **scripted fake model**, so the tests are fast, free and
deterministic: they check the tool loop, the booking rules, the API and the guardrails
without needing a GPU or a running LLM.

## Project structure

```
src/clinic_assistant/
  clinic.py         clinic catalogue loaded from JSON
  scheduling.py     start times and overlaps (pure functions)
  booking.py        booking rules: slots, book, cancel, hand-over
  repository.py     SQLite storage
  tools.py          tool schemas and handlers for the agent
  llm.py            Ollama client behind a small ChatModel interface
  prompts.py        system prompt with the rules and today's date
  agent.py          the agent loop
  conversations.py  conversation history, trimmed safely
  api.py            FastAPI app and staff endpoints
  web/index.html    bilingual web chat
config/clinic.json  services, doctors and opening hours
tests/              58 tests, no LLM needed
```

## Next steps

- Connect a messaging channel (WhatsApp Business API or Telegram) to `/api/chat`
- Sync appointments to Google Calendar
- Send reminders the day before each appointment

The clinic in this demo is fictional.
