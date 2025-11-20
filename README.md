# MediSight AI

Local prototype Streamlit app for medical diagnosis analytics and RAG-enabled queries.

Run locally:

```bat
cd /d "C:\Users\Ike\OneDrive\Documents\Academic Work\Level 400 First Semester\AI & Expert Systems\medical_diagonsis"
py -3 -m venv C:\Users\Ike\venvs\medisight_venv
C:\Users\Ike\venvs\medisight_venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Set `OPENAI_API_KEY` environment variable to use the RAG Q&A features.
