# P3: Voice AI Companion & Real-Time Audio Sentiment Analyzer

A production-ready Voice AI Companion built using **Streamlit**, **Groq Whisper API (`whisper-large-v3`)**, and **OpenRouter AI Engine**. This multimodal agent records user speech, processes it locally via hardware audio buffers, transcribes it instantly with lower-latency transcription endpoints, and performs emotional tone diagnostics alongside context-aware AI recommendations.

## 🚀 Architectural Advantages

- **Dual-Client Framework:** Segregates heavy audio transcription pipelines (`Groq API`) from cognitive reasoning steps (`OpenRouter`), ensuring extreme responsiveness.
- **Hardware Bound Capture Layer:** Integrates native micro-channel recording via `sounddevice` into standard `int16` mono arrays for seamless file saving configurations.
- **Empathetic Decision Parsing:** Implements automated token parsing over dynamic prompts, isolating semantic text components under strict classification formatting.

## 🛠️ Tech Stack

- **Audio Processing Engine:** Sounddevice & Scipy / Wave Drivers
- **STT (Speech-to-Text):** Groq API (OpenAI Compliant Architecture)
- **Cognitive Text LLM:** OpenRouter Auto Model Engine
- **Presentation Layer:** Streamlit Web Framework

## 🏃 Execution Commands

1. Fill your local credentials inside the `.env` context:
   ```env
   GROQ_API_KEY=your_secured_groq_key
   OPENROUTER_API_KEY=your_openrouter_key
   ```
