import numpy as np

class DenseLayer:
    def __init__(self, input_dim, output_dim):
        # He (Kaiming) Initialization for weights, zeros for biases
        self.W = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        self.b = np.zeros((1, output_dim))
        
        # Caches to store values during forward pass for the backward pass
        self.X = None
        self.dW = None
        self.db = None

    def forward(self, X):
        # Cache the input X because we need it to calculate dW in the backward pass
        self.X = X
        return np.dot(X, self.W) + self.b

    def backward(self, d_out):
        # d_out is the gradient of the loss w.r.t the output of this layer (dL/dZ)
        # We compute gradients w.r.t parameters
        self.dW = np.dot(self.X.T, d_out)
        self.db = np.sum(d_out, axis=0, keepdims=True)
        
        # Compute gradient w.r.t input to pass down to the previous layer (dL/dX)
        d_X = np.dot(d_out, self.W.T)
        return d_X

class ReLULayer:
    def __init__(self):
        self.z = None

    def forward(self, z):
        # Cache the input z because its sign determines the gradient
        self.z = z
        return np.maximum(0, z)

    def backward(self, d_out):
        # Gradient is d_out where z > 0, else 0
        d_z = d_out.copy()
        d_z[self.z <= 0] = 0
        return d_z
def compute_mse_loss_and_gradient(y_pred, y_true):
    num_samples = y_pred.shape[0]
    
    # Forward: Calculate scalar loss
    loss = np.mean((y_pred - y_true) ** 2)
    
    # Backward: Initial gradient to kick off backpropagation (dL/dy_pred)
    d_loss = (2.0 / num_samples) * (y_pred - y_true)
    
    return loss, d_loss

#  A single trainig step 
# 1. Generate dummy data (Batch size = 3, Input features = 4)
np.random.seed(42)
X = np.random.randn(3, 4)
y_true = np.array([[1.0], [0.0], [1.0]]) # Targets

# 2. Instantiate layers (Input: 4 -> Hidden: 3 -> Output: 1)
layer1 = DenseLayer(input_dim=4, output_dim=3)
activation1 = ReLULayer()
layer2 = DenseLayer(input_dim=3, output_dim=1)

# --- THE FORWARD PASS ---
z1 = layer1.forward(X)
a1 = activation1.forward(z1)
y_pred = layer2.forward(a1)

loss, d_loss = compute_mse_loss_and_gradient(y_pred, y_true)
print(f"Forward Pass Loss: {loss:.4f}")

# --- THE BACKWARD PASS (Backpropagation) ---
# We feed the loss gradient backward through the layers in exact reverse order
d_a1 = layer2.backward(d_loss)      # Updates layer2.dW, layer2.db; returns dL/da1
d_z1 = activation1.backward(d_a1)   # Passes gradient through ReLU; returns dL/dz1
d_X  = layer1.backward(d_z1)       # Updates layer1.dW, layer1.db; returns dL/dX

print("\nBackpropagation Successful!")
print("Layer 2 Weights Gradient Shape:", layer2.dW.shape)
print("Layer 1 Weights Gradient Shape:", layer1.dW.shape)