# components/voice_handler.py

from gtts import gTTS
import speech_recognition as sr
import os
from tempfile import NamedTemporaryFile

# Make sure the temp directory exists for file storage
TEMP_DIR = "temp"
if not os.path.exists(TEMP_DIR):
    os.makedirs(TEMP_DIR)

def text_to_speech(text: str, filename: str = "bot_question.mp3"):
    """
    Converts text to speech using gTTS and saves it to a file.
    
    This file can then be played by st.audio in app.py.
    """
    filepath = os.path.join(TEMP_DIR, filename)
    try:
        tts = gTTS(text=text, lang='en')
        tts.save(filepath)
        print(f"TTS saved to {filepath}")
    except Exception as e:
        print(f"Error in text-to-speech (gTTS): {e}")
        # In case of an error, ensure no old file remains to prevent playing wrong audio
        if os.path.exists(filepath):
            os.remove(filepath)
        raise

def speech_to_text(audio_file_path: str) -> str:
    """
    Converts an audio file (recorded by streamlit-audio-recorder) to text.
    
    Uses SpeechRecognition's Google Web Speech API for simplicity and reliability.
    """
    r = sr.Recognizer()
    
    # We must convert the input audio (which is typically a WAV from the recorder)
    # to an AudioFile format for the recognizer.
    with sr.AudioFile(audio_file_path) as source:
        audio = r.record(source) # Read the entire audio file

    try:
        # Use Google's free speech recognition for simplicity
        text = r.recognize_google(audio)
        return text
    except sr.UnknownValueError:
        raise Exception("Google Speech Recognition could not understand audio.")
    except sr.RequestError as e:
        raise Exception(f"Could not request results from Google Speech Recognition service; {e}")
    except Exception as e:
        raise Exception(f"An unexpected error occurred during transcription: {e}")