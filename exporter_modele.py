
import mlflow
import mlflow.sklearn

# Connexion au Registry du TP4
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Charger le modèle champion
model = mlflow.sklearn.load_model(
    "models:/churn-model@champion"
)

# Exporter le modèle dans un dossier
mlflow.sklearn.save_model(
    model,
    "model",
    serialization_format="cloudpickle"
)

print("Champion exporté dans le dossier model/")
