from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import uvicorn
import os

from model import GAT
from dataset import load_cora_dataset

# Initialize FastAPI app
app = FastAPI(
    title="Cora Paper Categorization API",
    description="API for predicting paper categories using GAT with PyTorch Geometric",
    version="1.0.0"
)

# Global variables for model and data
model = None
data = None
dataset = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class PredictionResponse(BaseModel):
    node_id: int
    predicted_class: int
    class_name: str

# Class names for Cora dataset (for better interpretability)
CORA_CLASSES = [
    "Case_Based",
    "Genetic_Algorithms",
    "Neural_Networks",
    "Probabilistic_Methods",
    "Reinforcement_Learning",
    "Rule_Learning",
    "Theory"
]

@app.on_event("startup")
def load_resources():
    global model, data, dataset
    
    print("Loading dataset...")
    dataset = load_cora_dataset('data/Cora')
    data = dataset[0].to(device)
    
    print("Loading model...")
    model = GAT(
        in_channels=dataset.num_features,
        hidden_channels=8,
        out_channels=dataset.num_classes,
        heads=8
    ).to(device)
    
    model_path = 'model_weights/gat_cora.pth'
    if not os.path.exists(model_path):
        raise RuntimeError(f"Model weights not found at {model_path}. Please run train.py first.")
        
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    print("Resources loaded successfully.")

@app.get("/")
def root():
    return {"message": "Welcome to the Cora GAT Categorization API."}

@app.get("/predict/{node_id}", response_model=PredictionResponse)
def predict(node_id: int):
    if node_id < 0 or node_id >= data.num_nodes:
        raise HTTPException(status_code=404, detail=f"Node ID {node_id} out of bounds (0-{data.num_nodes - 1})")
        
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        prediction = out[node_id].argmax(dim=-1).item()
        
    return PredictionResponse(
        node_id=node_id,
        predicted_class=prediction,
        class_name=CORA_CLASSES[prediction]
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
