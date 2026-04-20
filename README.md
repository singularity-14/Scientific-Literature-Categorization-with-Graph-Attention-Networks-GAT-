# Scientific Literature Categorization with Graph Attention Networks (GAT)

This project demonstrates a production-grade machine learning workflow for categorizing scientific papers using Graph Neural Networks (GNN). It was developed as part of a CERN Machine Learning Engineer application to showcase expertise in GNN theory, MLOps, Docker, and Kubernetes.

## Project Highlights
- **Model:** Graph Attention Network (GAT) with Multi-head Attention for adaptive local feature learning.
- **Dataset:** Cora Citation Network (Node Classification).
- **Architecture:** Modular Python package structure.
- **Deployment:** Containerized FastAPI microservice with Kubernetes orchestration.
- **Infrastructure Awareness:** Optimized for environments with severe storage constraints (e.g., automated redirection of large temporary artifacts).

## Performance
- **Test Accuracy:** ~81.5% (Achieved on standard Cora benchmark).

## Repository Structure
- `src/dataset.py`: Data ingestion and preprocessing using PyTorch Geometric.
- `src/model.py`: GAT model definition with multi-head attention.
- `src/train.py`: training script with weight persistence.
- `src/api.py`: FastAPI inference service.
- `Dockerfile`: Multi-stage build for a lightweight production image.
- `k8s/`: Kubernetes manifests for scalable deployment.

## Getting Started

### Local Setup
1. **Initialize Environment:**
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run Training:**
   ```bash
   python src/train.py
   ```
4. **Launch Inference API:**
   ```bash
   python src/api.py
   ```
5. **Test Prediction:** `GET http://localhost:8000/predict/1`

### Kubernetes Deployment
1. **Build Image in Minikube:**
   ```bash
   minikube image build -t cora-classifier:latest .
   ```
2. **Deploy to Cluster:**
   ```bash
   kubectl apply -f k8s/
   ```

## Troubleshooting & MLOps Notes
- **Storage Constraints:** If your primary drive is low on space, the build process is configured to use alternative temporary directories via environment variable redirection.
- **Cluster Connectivity:** Ensure Minikube is active and your context matches (`kubectl config current-context`).

