import speech_recognition as sr
from gtts import gTTS

def speech_to_text(audio_file_path: str) -> str:
    """Converts a WAV audio file to text using Google's free SpeechRecognition API."""
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_file_path) as source:
        audio_data = recognizer.record(source)
        try:
            return recognizer.recognize_google(audio_data)
        except sr.UnknownValueError:
            return "Error: Speech recognition could not understand the audio."
        except sr.RequestError as e:
            return f"Error: Could not request results; {e}"

def text_to_speech(text: str, output_path: str = "zenlearn_response.mp3") -> str:
    """Converts text to speech using Google TTS (gTTS) and saves as an MP3."""
    tts = gTTS(text=text, lang='en', slow=False)
    tts.save(output_path)
    return output_path