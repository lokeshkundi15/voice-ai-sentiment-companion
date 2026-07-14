import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
import os
import sounddevice as sd
import wave
import numpy as np

load_dotenv()

# 1. ఆడియోను టెక్స్ట్‌గా మార్చడానికి ఉచిత Groq API క్లయింట్
# (దీనికోసం మీ .env లో GROQ_API_KEY ఉండాలి)
groq_client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY")
)

# 2. సెంటిమెంట్ మరియు సలహాల కోసం ఓపెన్‌రౌటర్ క్లయింట్ (ఇది ఉచిత టెక్స్ట్ మోడల్స్ వాడుకుంటుంది)
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

st.set_page_config(
    page_title="Audio Sentiment Analyzer",
    page_icon="🎤"
)

st.title("Audio Sentiment Analyzer")
st.write("Record your voice and get sentiment analysis of your speech!")

def sentiment_analysis(text):
    prompt = '''
    You are an AI agent that will analyze the sentiment of a provided text.
    Return only one sentiment from this list: happy, sad, angry, neutral, excited, frustrated, content, anxious.
    Base your analysis on the emotional tone and context of the speech.
    '''
    # టెక్స్ట్ కోసం ఓపెన్‌రౌటర్ ఉచిత ఆటో మోడల్ వాడుతున్నాము
    response = openrouter_client.chat.completions.create(
        model="openrouter/auto",  
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": text}
        ]
    )
    return response.choices[0].message.content.strip().lower()

def whisper_transcription(audio_file_path):
    with open(audio_file_path, "rb") as audio_file:
        # ఓపెన్‌రౌటర్ కి బదులుగా పూర్తిగా ఉచిత Groq Whisper మోడల్‌ను వాడుతున్నాము
        transcript = groq_client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=audio_file,
            response_format="text"
        )
    return transcript

def record_audio(duration):
    try:
        fs = 44100  # Sample rate
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
        st.info("🎤 Recording in progress...")
        sd.wait()  # Wait until recording is finished
        return recording, fs
    except Exception as e:
        st.error(f"Recording failed: {str(e)}")
        st.info("Please check if your microphone is properly connected and enabled.")
        return None, None

def get_recommendations(sentiment, transcription):
    prompt = f'''
    Based on the user's speech: "{transcription}"
    and their detected emotion: "{sentiment}"
    
    Provide a short, empathetic response (2-3 sentences) and one specific recommendation 
    that could help improve their mood or maintain their positive state.
    
    Format your response as:
    Response: [empathetic response]
    Recommendation: [specific actionable suggestion]
    '''
    response = openrouter_client.chat.completions.create(
        model="openrouter/auto",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": "Generate recommendation"}
        ]
    )
    return response.choices[0].message.content

def main():
    st.header("Voice Recording")
    duration = st.slider("Recording duration (seconds)", 1, 10, 5)
    
    if st.button("Start Recording"):
        with st.spinner("Recording..."):
            recording, fs = record_audio(duration)
        
        if recording is not None and fs is not None:
            filename = "temp_recording.wav"
            try:
                # ఆడియో ఫైల్ సేవ్ చేయడం
                with wave.open(filename, 'wb') as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(fs)
                    wf.writeframes(recording.tobytes())
                st.success("Recording saved!")
                
                # 🔥 టెస్టింగ్ ట్రిక్: మీరు మాట్లాడింది మీకే వినిపించడానికి ప్లేయర్
                st.write("🎵 Listen to your recorded voice below:")
                st.audio(filename)
                
                with st.spinner("Processing audio with Free Groq API..."):
                    try:
                        transcription = whisper_transcription(filename)
                        st.subheader("Transcription:")
                        st.write(transcription)
                        
                        sentiment = sentiment_analysis(transcription)
                        st.subheader("Sentiment Analysis:")
                        st.write(sentiment)
                        
                        st.subheader("AI Companion Response:")
                        with st.spinner("Generating personalized response..."):
                            recommendations = get_recommendations(sentiment, transcription)
                            
                            response_parts = recommendations.split("Recommendation:")
                            
                            if len(response_parts) >= 2:
                                response = response_parts[0].replace("Response:", "").strip()
                                recommendation = response_parts[1].strip()
                                
                                st.markdown(f"💭 **Response:** {response}")
                                st.markdown(f"💡 **Recommendation:** {recommendation}")
                            else:
                                st.write(recommendations)
                        
                    except Exception as e:
                        st.error(f"An error occurred: {str(e)}")
                
                if os.path.exists(filename):
                    os.remove(filename)
            
            except Exception as e:
                st.error(f"Error saving recording: {str(e)}")
        else:
            st.warning("Recording failed. Please try again.")

if __name__ == "__main__":
    main()