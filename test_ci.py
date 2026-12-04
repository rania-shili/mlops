# ===== 1. Préparer l'environnement AVANT d'importer l'application =====
import os

# app.py lit MODEL_URI au moment de l'import
# On lui indique le dossier "model"
os.environ["MODEL_URI"] = "model"

from fastapi.testclient import TestClient
from app import app


# Créer un faux client HTTP sans démarrer de serveur ni utiliser de port
client = TestClient(app)


# ===== 2. Définir un client type =====
# Ce client sera réutilisé dans plusieurs tests
CLIENT = {
    "age": 35,
    "salaire": 2500,
    "abonnement": "Standard",
    "anciennete": 1,
    "consommation": 10
}


# ===== 3. Les tests =====
# Chaque fonction test_... est exécutée automatiquement par pytest


def test_health():
    reponse = client.get("/health")

    assert reponse.status_code == 200
    assert reponse.json() == {"status": "ok"}


def test_client_a_risque_part():
    # Faible consommation et faible ancienneté :
    # le modèle doit prédire un départ
    reponse = client.post("/predict", json=CLIENT)

    assert reponse.status_code == 200
    assert reponse.json()["churn"] == 1


def test_client_fidele_reste():
    # Client fidèle : ancienneté et consommation élevées
    fidele = dict(
        CLIENT,
        age=50,
        salaire=4000,
        abonnement="Premium",
        anciennete=10,
        consommation=80
    )

    reponse = client.post("/predict", json=fidele)

    assert reponse.status_code == 200
    assert reponse.json()["churn"] == 0


def test_donnee_invalide_refusee():
    # Une valeur incorrecte doit être rejetée par l'API
    mauvais = dict(CLIENT, age="abc")

    reponse = client.post("/predict", json=mauvais)

    assert reponse.status_code == 422  # Données invalides