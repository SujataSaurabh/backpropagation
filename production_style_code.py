
import numpy as np
from forward_backward_loop import DenseLayer, ReLULayer, compute_mse_loss_and_gradient

class SGDMomentum:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocities = {} # Stores momentum tracking for each layer

    def step(self, layers):
        for idx, layer in enumerate(layers):
            if not hasattr(layer, 'W'): 
                continue # Skip activation layers without parameters
            
            # Initialize velocity tracking arrays if they don't exist
            if idx not in self.velocities:
                self.velocities[idx] = {
                    'vW': np.zeros_like(layer.W),
                    'vb': np.zeros_like(layer.b)
                }
            
            v = self.velocities[idx]
            
            # Update velocities: v = momentum * v + lr * gradient
            v['vW'] = self.momentum * v['vW'] + self.lr * layer.dW
            v['vb'] = self.momentum * v['vb'] + self.lr * layer.db
            
            # Apply updates to parameters
            layer.W -= v['vW']
            layer.b -= v['vb']

class SequentialModel:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, X):
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, d_loss):
        # Backpropagation requires traversing the layers in exact reverse order
        d_out = d_loss
        for layer in reversed(self.layers):
            d_out = layer.backward(d_out)
        return d_out

# Production style training loop 
'''
We generate here a synthetic dataset, instantiate our custom SequentialModel, 
use the SGDMomentum optimizer, and run it for several epochs. 
The training loop looks cleaner becomes when the architecture is properly decoupled.
'''


# 1. Setup Synthetic Data (Binary classification style regression task)
np.random.seed(42)
X_train = np.random.randn(100, 4)  # 100 samples, 4 features
# Target is a non-linear combination of inputs
y_train = (X_train[:, 0:1] * X_train[:, 1:2] + X_train[:, 2:3] > 0.5).astype(float)

# 2. Instantiate the Pipeline
model = SequentialModel([
    DenseLayer(input_dim=4, output_dim=8),
    ReLULayer(),
    DenseLayer(input_dim=8, output_dim=1)
])

optimizer = SGDMomentum(lr=0.05, momentum=0.9)

# 3. The Training Loop
epochs = 20
batch_size = 20
num_samples = X_train.shape[0]

print("Starting Training Loop...")
print("-" * 30)

for epoch in range(epochs):
    # Shuffle dataset every epoch for true stochastic behavior
    indices = np.arange(num_samples)
    np.random.shuffle(indices)
    X_shuffled = X_train[indices]
    y_shuffled = y_train[indices]
    
    epoch_loss = 0
    num_batches = num_samples // batch_size
    
    for b in range(num_batches):
        start_idx = b * batch_size
        end_idx = start_idx + batch_size
        
        X_batch = X_shuffled[start_idx:end_idx]
        y_batch = y_shuffled[start_idx:end_idx]
        
        # Step A: Forward Pass
        y_pred = model.forward(X_batch)
        
        # Step B: Compute Loss and Initial Gradient
        loss, d_loss = compute_mse_loss_and_gradient(y_pred, y_batch)
        epoch_loss += loss
        
        # Step C: Backward Pass (Backpropagation)
        model.backward(d_loss)
        
        # Step D: Optimization (Update weights and biases)
        optimizer.step(model.layers)
        
    average_epoch_loss = epoch_loss / num_batches
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:02d}/{epochs} | Average MSE Loss: {average_epoch_loss:.4f}")

print("-" * 30)
print("Training Complete!")