import torch
import torch.nn.functional as F
from dataset import load_cora_dataset
from model import GAT
import os

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    dataset = load_cora_dataset(root_dir='data/Cora')
    data = dataset[0].to(device)

    # Initialize model
    model = GAT(
        in_channels=dataset.num_features,
        hidden_channels=8,
        out_channels=dataset.num_classes,
        heads=8
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)

    best_val_acc = 0
    epochs = 200

    print("Starting training...")
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        
        # Loss only on training nodes
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            pred = model(data.x, data.edge_index).argmax(dim=-1)
            correct_val = (pred[data.val_mask] == data.y[data.val_mask]).sum()
            val_acc = int(correct_val) / int(data.val_mask.sum())
            
        if epoch % 20 == 0:
            print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Val Acc: {val_acc:.4f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Save the best model
            os.makedirs('model_weights', exist_ok=True)
            torch.save(model.state_dict(), 'model_weights/gat_cora.pth')

    # Testing best model
    model.load_state_dict(torch.load('model_weights/gat_cora.pth', weights_only=True))
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index).argmax(dim=-1)
        correct_test = (pred[data.test_mask] == data.y[data.test_mask]).sum()
        test_acc = int(correct_test) / int(data.test_mask.sum())
        print(f'Test Accuracy (Best Val Model): {test_acc:.4f}')

if __name__ == '__main__':
    train()
