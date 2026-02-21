from audio_utils import speech_to_text, text_to_speech
from agent import ZenLearnAgent

def run_pipeline(audio_input_path: str):
    print("Initializing ZenLearn Pipeline...")
    agent = ZenLearnAgent()
    
    # --- STEP 1 & 2: Speech to Text ---
    print(f"\n--> 1. Transcribing {audio_input_path}...")
    query = speech_to_text(audio_input_path)
    print(f"Transcribed Query: '{query}'")
    
    if "Error:" in query:
        print("Pipeline stopped due to audio transcription error.")
        return

    # --- STEP 3, 4 & 5: LangGraph Routing & Structuring ---
    print("\n--> 2. Agent is thinking, searching, and structuring...")
    structured_data = agent.process_query(query)
    
    print("\n--- FINAL STRUCTURED OUTPUT ---")
    print(structured_data.model_dump_json(indent=2))
    
    # --- STEP 6: Text to Speech ---
    print("\n--> 3. Generating audio response...")
    audio_output = text_to_speech(structured_data.final_answer, output_path="zenlearn_response.mp3")
    print(f"Audio successfully saved to: {audio_output}")

if __name__ == "__main__":
    # To run this:
    # 1. Create a folder called 'data' and put a PDF in it.
    # 2. Run `python ingest.py` to build the RAG database.
    # 3. Put a sample WAV file named 'test_audio.wav' in the root directory.
    # 4. Run `python main.py`
    run_pipeline("sales2.wav")