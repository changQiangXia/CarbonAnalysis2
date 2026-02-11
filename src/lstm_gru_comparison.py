"""
LSTM vs GRU Comparison for Monthly Carbon Emission Prediction
Using PyTorch
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class LSTMModel(nn.Module):
    """LSTM Model for Time Series Prediction"""
    def __init__(self, input_size, hidden_size=50, num_layers=2, output_size=5, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))  # out: (batch, seq_len, hidden_size)
        
        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out


class GRUModel(nn.Module):
    """GRU Model for Time Series Prediction"""
    def __init__(self, input_size, hidden_size=50, num_layers=2, output_size=5, dropout=0.2):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                         batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward propagate GRU
        out, _ = self.gru(x, h0)  # out: (batch, seq_len, hidden_size)
        
        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out


def create_sequences(data, lookback=12):
    """Create sequences for time series prediction"""
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback])
    return np.array(X), np.array(y)


def train_model(model, train_loader, val_loader, epochs=100, learning_rate=0.001, device='cpu'):
    """Train the model"""
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
    
    return train_losses, val_losses


def evaluate_model(model, X_test, y_test, scaler, target_idx=-1, device='cpu'):
    """Evaluate model performance"""
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test).to(device)
        y_pred = model(X_test_tensor).cpu().numpy()
    
    # Inverse transform
    y_test_original = scaler.inverse_transform(y_test)[:, target_idx]
    y_pred_original = scaler.inverse_transform(y_pred)[:, target_idx]
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test_original, y_pred_original))
    mae = mean_absolute_error(y_test_original, y_pred_original)
    mape = np.mean(np.abs((y_test_original - y_pred_original) / (y_test_original + 1e-10))) * 100
    r2 = r2_score(y_test_original, y_pred_original)
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R2': r2
    }, y_pred_original, y_test_original


def run_lstm_gru_comparison(df_monthly, lookback=12, test_size=24, epochs=100, batch_size=16):
    """Main comparison function"""
    
    print("=" * 70)
    print("LSTM vs GRU Comparison for Monthly Carbon Emission Prediction")
    print("=" * 70)
    
    # Prepare features
    feature_cols = ['Construction_Area', 'Industrial_Structure', 
                   'Industrial_Value_Added', 'Energy_Intensity', 'Carbon_Emissions']
    
    # Get data
    data = df_monthly[feature_cols].values
    
    print(f"\nData shape: {data.shape}")
    print(f"Features: {feature_cols}")
    print(f"Lookback window: {lookback} months")
    print(f"Test size: {test_size} months")
    
    # Normalize
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Create sequences
    X, y = create_sequences(data_scaled, lookback)
    print(f"Sequence shape: X={X.shape}, y={y.shape}")
    
    # Split train/test
    X_train, X_test = X[:-test_size], X[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]
    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Test: X={X_test.shape}, y={y_test.shape}")
    
    # Further split train into train/val
    val_size = int(0.1 * len(X_train))
    X_val, y_val = X_train[-val_size:], y_train[-val_size:]
    X_train, y_train = X_train[:-val_size], y_train[:-val_size]
    
    # Create data loaders
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Target index
    target_idx = feature_cols.index('Carbon_Emissions')
    
    input_size = len(feature_cols)
    output_size = len(feature_cols)
    
    results = {}
    
    # =========================================================================
    # LSTM Model
    # =========================================================================
    print("\n" + "=" * 70)
    print("Training LSTM Model...")
    print("=" * 70)
    
    lstm_model = LSTMModel(input_size, hidden_size=50, num_layers=2, 
                          output_size=output_size, dropout=0.2).to(device)
    print(lstm_model)
    
    lstm_train_losses, lstm_val_losses = train_model(
        lstm_model, train_loader, val_loader, 
        epochs=epochs, learning_rate=0.001, device=device
    )
    
    lstm_metrics, y_pred_lstm, y_true = evaluate_model(
        lstm_model, X_test, y_test, scaler, target_idx, device
    )
    results['LSTM'] = lstm_metrics
    results['LSTM_train_loss'] = lstm_train_losses
    results['LSTM_val_loss'] = lstm_val_losses
    results['LSTM_pred'] = y_pred_lstm
    
    print("\nLSTM Results:")
    for k, v in lstm_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # =========================================================================
    # GRU Model
    # =========================================================================
    print("\n" + "=" * 70)
    print("Training GRU Model...")
    print("=" * 70)
    
    gru_model = GRUModel(input_size, hidden_size=50, num_layers=2,
                        output_size=output_size, dropout=0.2).to(device)
    print(gru_model)
    
    gru_train_losses, gru_val_losses = train_model(
        gru_model, train_loader, val_loader,
        epochs=epochs, learning_rate=0.001, device=device
    )
    
    gru_metrics, y_pred_gru, _ = evaluate_model(
        gru_model, X_test, y_test, scaler, target_idx, device
    )
    results['GRU'] = gru_metrics
    results['GRU_train_loss'] = gru_train_losses
    results['GRU_val_loss'] = gru_val_losses
    results['GRU_pred'] = y_pred_gru
    results['y_true'] = y_true
    
    print("\nGRU Results:")
    for k, v in gru_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # =========================================================================
    # Comparison Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    
    comparison_df = pd.DataFrame([results['LSTM'], results['GRU']], 
                                  index=['LSTM', 'GRU'])
    print("\n", comparison_df)
    
    winner = comparison_df['RMSE'].idxmin()
    print(f"\n🏆 Winner (by RMSE): {winner}")
    print(f"   RMSE: {comparison_df.loc[winner, 'RMSE']:.4f}")
    print(f"   R²: {comparison_df.loc[winner, 'R2']:.4f}")
    
    # =========================================================================
    # Visualization
    # =========================================================================
    print("\nGenerating comparison plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Training Loss
    ax = axes[0, 0]
    ax.plot(results['LSTM_train_loss'], label='LSTM Train', color='blue')
    ax.plot(results['LSTM_val_loss'], label='LSTM Val', color='blue', linestyle='--')
    ax.plot(results['GRU_train_loss'], label='GRU Train', color='red')
    ax.plot(results['GRU_val_loss'], label='GRU Val', color='red', linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (MSE)')
    ax.set_title('Training Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: LSTM Prediction
    ax = axes[0, 1]
    ax.plot(y_true, label='Actual', color='black', linewidth=2)
    ax.plot(results['LSTM_pred'], label='LSTM', color='blue', alpha=0.7)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Carbon Emissions')
    ax.set_title(f'LSTM Prediction (RMSE: {results["LSTM"]["RMSE"]:.4f})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: GRU Prediction
    ax = axes[1, 0]
    ax.plot(y_true, label='Actual', color='black', linewidth=2)
    ax.plot(results['GRU_pred'], label='GRU', color='red', alpha=0.7)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Carbon Emissions')
    ax.set_title(f'GRU Prediction (RMSE: {results["GRU"]["RMSE"]:.4f})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Scatter
    ax = axes[1, 1]
    ax.scatter(y_true, results['LSTM_pred'], label='LSTM', alpha=0.6, color='blue')
    ax.scatter(y_true, results['GRU_pred'], label='GRU', alpha=0.6, color='red')
    min_val, max_val = min(y_true.min(), results['LSTM_pred'].min(), results['GRU_pred'].min()), \
                       max(y_true.max(), results['LSTM_pred'].max(), results['GRU_pred'].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', label='Perfect')
    ax.set_xlabel('Actual')
    ax.set_ylabel('Predicted')
    ax.set_title('Prediction Scatter Plot')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/lstm_gru_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig('results/lstm_gru_comparison.pdf', dpi=300, bbox_inches='tight')
    print("Saved: results/lstm_gru_comparison.png")
    
    comparison_df.to_csv('results/lstm_gru_metrics.csv')
    print("Saved: results/lstm_gru_metrics.csv")
    
    # Save models
    torch.save(lstm_model.state_dict(), 'results/lstm_model.pth')
    torch.save(gru_model.state_dict(), 'results/gru_model.pth')
    print("Saved: results/lstm_model.pth, gru_model.pth")
    
    return results


if __name__ == '__main__':
    from data_preprocessing import load_monthly_data, clean_data
    
    print("Loading monthly data...")
    df = load_monthly_data('data/dataset2')
    df = clean_data(df)
    
    print(f"\nMonthly data loaded: {df.shape}")
    print(f"Provinces: {df['Province'].nunique()}")
    print(f"Date range: {df['Year'].min()}-{df['Year'].max()}")
    
    results = run_lstm_gru_comparison(df, lookback=12, test_size=24, epochs=50, batch_size=16)
