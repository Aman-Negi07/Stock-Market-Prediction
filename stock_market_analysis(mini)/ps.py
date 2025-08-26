import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from keras.models import load_model
import streamlit as st

# Define the date range
start = '2010-01-01'
end = '2024-11-09'

# Custom HTML and CSS for styling
st.markdown("""
    <style>
        body {
            background-color: #f7f9fc;
            font-family: Arial, sans-serif;
        }
        .title {
            font-size: 50px;
            font-weight: bold;
            color: #4CAF50;
            text-align: center;
            margin-bottom: 20px;
        }
        .subheader {
            font-size: 24px;
            font-weight: bold;
            color: #333;
            margin-top: 30px;
            text-align: left;
        }
        .container {
            background-color: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0px 4px 6px rgba(0, 0, 0, 0.1);
            margin-bottom: 30px;
        }
        .footer {
            margin-top: 20px;
            text-align: center;
            font-size: 14px;
            color: #888;
        }
    </style>
""", unsafe_allow_html=True)

# Title Section
st.markdown('<div class="title">Stock Trend Prediction</div>', unsafe_allow_html=True)

# User Input for Stock Ticker
user_input = st.text_input('Enter Stock Ticker (e.g., AAPL)', 'AAPL')

# Download stock data
df = yf.download(user_input, start, end)

# Display Stock Data Description
st.markdown('<div class="subheader">Data from 2010-2024</div>', unsafe_allow_html=True)
st.markdown('<div class="container">', unsafe_allow_html=True)
st.write(df.describe())
st.markdown('</div>', unsafe_allow_html=True)

# Visualization - Closing Price vs Time
st.markdown(f'<div class="subheader">Closing Price vs Time Chart for {user_input}</div>', unsafe_allow_html=True)
fig = plt.figure(figsize=(12, 6))
plt.plot(df.Close, label="Closing Price", color='blue')
plt.xlabel("Date")
plt.ylabel("Price")
plt.title(f"Closing Price for {user_input}")
plt.legend()
st.pyplot(fig)

# Visualization - Closing Price with 100MA
st.markdown(f'<div class="subheader">Closing Price vs Time Chart with 100MA for {user_input}</div>', unsafe_allow_html=True)
ma100 = df.Close.rolling(100).mean()
fig = plt.figure(figsize=(12, 6))
plt.plot(ma100, label="100MA", color='red')
plt.plot(df.Close, label="Closing Price", color='blue')
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
st.pyplot(fig)

# Visualization - Closing Price with 100MA and 200MA
st.markdown(f'<div class="subheader">Closing Price vs Time Chart with 100MA and 200MA for {user_input}</div>', unsafe_allow_html=True)
ma200 = df.Close.rolling(200).mean()
fig = plt.figure(figsize=(12, 6))
plt.plot(ma100, label="100MA", color='red')
plt.plot(ma200, label="200MA", color='green')
plt.plot(df.Close, label="Closing Price", color='blue')
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
st.pyplot(fig)

# Splitting Data for Training and Testing
data_training = pd.DataFrame(df['Close'][0:int(len(df) * 0.70)]) 
data_testing = pd.DataFrame(df['Close'][int(len(df) * 0.70):int(len(df))])

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range=(0, 1))
data_training_array = scaler.fit_transform(data_training)

# Load Pretrained Model
model = load_model('kerass_model.h5')

# Preparing Test Data
past_100_days = data_training.tail(100)
final_df = pd.concat([past_100_days, data_testing], ignore_index=True)
input_data = scaler.fit_transform(final_df)

x_test = []
y_test = []

for i in range(100, input_data.shape[0]):
    x_test.append(input_data[i - 100:i])
    y_test.append(input_data[i, 0])

x_test, y_test = np.array(x_test), np.array(y_test)

# Predictions
y_predicted = model.predict(x_test)
scaler = scaler.scale_

scale_factor = 1 / scaler[0]
y_predicted = y_predicted * scale_factor
y_test = y_test * scale_factor

# Visualization - Predictions vs Original
st.markdown(f'<div class="subheader">Predictions vs Original for {user_input}</div>', unsafe_allow_html=True)
fig2 = plt.figure(figsize=(12, 6))
plt.plot(y_test, label="Original Price", color='blue')
plt.plot(y_predicted, label="Predicted Price", color='red')
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
st.pyplot(fig2)

# Predict Next Day
real_data = [input_data[len(input_data) + 1 - 100:len(input_data + 1), 0]]
real_data = np.array(real_data)
real_data = np.reshape(real_data, (real_data.shape[0], real_data.shape[1], 1))
prediction = model.predict(real_data)
predicted_price = prediction * scale_factor
st.markdown(f'<div class="subheader">Prediction for Next Day: ${predicted_price[0][0]:.2f}</div>', unsafe_allow_html=True)

# Footer Section
st.markdown('<div class="footer">Made with ❤️ using Streamlit, Python, and Machine Learning</div>', unsafe_allow_html=True)
