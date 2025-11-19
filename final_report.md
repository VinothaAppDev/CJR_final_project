================================================
FILE: final_project.ipynb
================================================
# Jupyter notebook converted to Python script.

# Step 1: Imports
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# Step 2: Generate Synthetic Multivariate Time Series Data
t = np.arange(0, 500)
s1 = np.sin(0.02 * t) + np.random.normal(0, 0.1, 500)
s2 = 0.5 * s1 + np.random.normal(0, 0.2, 500)
s3 = np.cos(0.02 * t) + np.random.normal(0, 0.1, 500)
df = pd.DataFrame({'s1': s1, 's2': s2, 's3': s3})

# Step 3: Preprocessing and Sequence Creation
df = df.fillna(method='ffill')
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df)

def create_sequences(data, window=20):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window])
        y.append(data[i+window])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled, window=20)
split = int(len(X) * 0.8)
X_train, y_train = X[:split], y[:split]
X_test, y_test = X[split:], y[split:]

# Output:
#   /tmp/ipython-input-638823467.py:2: FutureWarning: DataFrame.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.

#     df = df.fillna(method='ffill')


# Step 4: SARIMAX Model (for s1 only)
from statsmodels.tsa.statespace.sarimax import SARIMAX

sarimax = SARIMAX(df['s1'], order=(1,1,1), seasonal_order=(1,1,0,12))
sarimax_fit = sarimax.fit(disp=False)
sarimax_predictions = sarimax_fit.forecast(len(df))
sarimax_pred_synced = sarimax_predictions[-len(y_test):]  # Align with test length

from sklearn.metrics import mean_squared_error, mean_absolute_error

# Rescale y_test for fair comparison
y_test_rescaled = scaler.inverse_transform(y_test)
sarimax_rmse = mean_squared_error(y_test_rescaled[:,0], sarimax_pred_synced) ** 0.5
sarimax_mae = mean_absolute_error(y_test_rescaled[:,0], sarimax_pred_synced)

print("SARIMAX RMSE:", sarimax_rmse)
print("SARIMAX MAE:", sarimax_mae)
# Output:
#   SARIMAX RMSE: 10.094116278838722

#   SARIMAX MAE: 10.092713549818933


# Step 5: Standard LSTM Model (multivariate)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

model = Sequential()
model.add(LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dense(y_train.shape[1]))
model.compile(loss='mse', optimizer='adam')
model.fit(X_train, y_train, epochs=40, batch_size=16, validation_split=0.1, verbose=0)

LSTM_predictions = model.predict(X_test)
lstm_pred_rescaled = scaler.inverse_transform(LSTM_predictions)
lstm_rmse = mean_squared_error(y_test_rescaled, lstm_pred_rescaled) ** 0.5
lstm_mae = mean_absolute_error(y_test_rescaled, lstm_pred_rescaled)

print("LSTM RMSE:", lstm_rmse)
print("LSTM MAE:", lstm_mae)
# Output:
#   /usr/local/lib/python3.12/dist-packages/keras/src/layers/rnn/rnn.py:199: UserWarning: Do not pass an `input_shape`/`input_dim` argument to a layer. When using Sequential models, prefer using an `Input(shape)` object as the first layer in the model instead.

#     super().__init__(**kwargs)

#   [1m3/3[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step 

#   LSTM RMSE: 0.13839132274447233

#   LSTM MAE: 0.10496218851391549


# Step 6: Attention-Based LSTM Model
from tensorflow.keras.layers import Input, MultiHeadAttention, Concatenate, Lambda
from tensorflow.keras.models import Model

input_layer = Input(shape=(X_train.shape[1], X_train.shape[2]))
lstm_out = LSTM(64, return_sequences=True)(input_layer)
attention_out = MultiHeadAttention(num_heads=2, key_dim=64)(lstm_out, lstm_out)
concat = Concatenate()([lstm_out, attention_out])
last_step = Lambda(lambda x: x[:, -1, :])(concat)
output_layer = Dense(y_train.shape[1])(last_step)
attn_model = Model(inputs=input_layer, outputs=output_layer)
attn_model.compile(optimizer='adam', loss='mse')
attn_model.fit(X_train, y_train, epochs=40, batch_size=16, validation_split=0.1, verbose=0)

advanced_LSTM_predictions = attn_model.predict(X_test)
attn_pred_rescaled = scaler.inverse_transform(advanced_LSTM_predictions)
attn_rmse = mean_squared_error(y_test_rescaled, attn_pred_rescaled) ** 0.5
attn_mae = mean_absolute_error(y_test_rescaled, attn_pred_rescaled)

print("Attention LSTM RMSE:", attn_rmse)
print("Attention LSTM MAE:", attn_mae)
# Output:
#   [1m3/3[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step 

#   Attention LSTM RMSE: 0.13844107113779566

#   Attention LSTM MAE: 0.10668755985135721


# Step 7: Compare All Models (Directional Accuracy and Plotting)
def directional_accuracy(y_true, y_pred):
    true_diff = np.diff(y_true, axis=0)
    pred_diff = np.diff(y_pred, axis=0)
    correct_dir = np.sum((true_diff * pred_diff) > 0)
    return correct_dir / len(true_diff)

# Use only first feature (s1) for all models
y_true_seq = y_test_rescaled[:,0]
sarimax_seq = sarimax_pred_synced
lstm_seq = lstm_pred_rescaled[:,0]
attn_seq = attn_pred_rescaled[:,0]

print("SARIMAX Directional Accuracy:", 
      directional_accuracy(np.array(y_true_seq).reshape(-1,1), np.array(sarimax_seq).reshape(-1,1)))
print("LSTM Directional Accuracy:", 
      directional_accuracy(np.array(y_true_seq).reshape(-1,1), np.array(lstm_seq).reshape(-1,1)))
print("Attention LSTM Directional Accuracy:", 
      directional_accuracy(np.array(y_true_seq).reshape(-1,1), np.array(attn_seq).reshape(-1,1)))

x_axis = np.arange(len(y_true_seq))
sarimax_pred_synced = sarimax_predictions[-len(y_true_seq):]   # Only last N values to match y_true_seq

plt.figure(figsize=(15, 6))
plt.plot(x_axis, y_true_seq, label='Actual', color='blue')
plt.plot(x_axis, sarimax_pred_synced, label='SARIMAX Predictions', color='red', alpha=0.7)
plt.plot(x_axis, lstm_seq, label='LSTM Predictions', color='green', alpha=0.7)
plt.plot(x_axis, attn_seq, label='Attention LSTM Predictions', color='orange', alpha=0.7)
plt.title('Actual vs Predicted Values for Time Series Models (Rescaled & Synced)')
plt.xlabel('Time Steps')
plt.ylabel('Target Variable')
plt.legend()
plt.show()

# Output:
#   SARIMAX Directional Accuracy: 0.47368421052631576

#   LSTM Directional Accuracy: 0.4105263157894737

#   Attention LSTM Directional Accuracy: 0.49473684210526314

#   <Figure size 1500x600 with 1 Axes>


