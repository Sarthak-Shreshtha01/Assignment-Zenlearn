import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
VECTOR_DB_PATH = "./chroma_db"
DATA_DIRECTORY = "./data" # Create a folder named 'data' and put sample PDFs here