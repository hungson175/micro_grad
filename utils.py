import torch
from datetime import datetime


def save_model(model, optimizer, max_iters):
    """Save the trained model with timestamp"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'bigram_model_{timestamp}.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'iter': max_iters,
        'timestamp': timestamp,
    }, filename)
    print(f"\nModel saved to {filename}")
    return filename


def load_model(filename, model_class, device):
    """Load a trained model from checkpoint"""
    model = model_class()
    checkpoint = torch.load(filename)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()  # Set to evaluation mode
    print(f"Model loaded from {filename}")
    print(f"  - Trained for {checkpoint['iter']} iterations")
    print(f"  - Saved at {checkpoint['timestamp']}")
    return model, checkpoint
