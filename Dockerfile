
# Image de base Python
FROM python:3.11-slim

# Dossier de travail
WORKDIR /app

# Installer les dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code et le modèle
COPY app.py .
COPY model/ model/

# Modèle par défaut
ENV MODEL_URI=model

# Port de l'API
EXPOSE 8000

# Démarrer FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
