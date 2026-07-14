import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
import os
import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np

load_dotenv()
client = OpenAI()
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
    response = client.chat.completions.create(
        model="gpt-5-nano",  
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": text}
        ]
    )
    return response.choices[0].message.content.strip().lower()

def whisper_transcription(audio_file_path):
    with open(audio_file_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="text"
        )
    return transcript

def record_audio(duration):
    try:
        fs = 44100  # Sample rate
        # Changed channels from 2 to 1 (mono)
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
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
    
    response = client.chat.completions.create(
        model="gpt-5-nano",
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
                write(filename, fs, recording)
                st.success("Recording saved!")
                
                with st.spinner("Processing audio..."):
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
                            
                            # Split and display response and recommendation separately
                            response_parts = recommendations.split("Recommendation:")
                            
                            if len(response_parts) >= 2:
                                response = response_parts[0].replace("Response:", "").strip()
                                recommendation = response_parts[1].strip()
                                
                                # Display with styling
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
