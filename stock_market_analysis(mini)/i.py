import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from keras.models import load_model
import streamlit as st

start='2010-01-01'
end='2024-11-9'

st.title('Stock Terend Prediction')

user_input=st.text_input('Enter Stock Ticker','AAPL')
df = yf.download(user_input, start, end)

#describing Data
st.subheader('Data from 2010-2024')
st.write(df.describe())

#Visulization
st.subheader(f'Closing Price vs Time chart for {user_input}')
fig=plt.figure(figsize=(12,6))
plt.plot(df.Close)
st.pyplot(fig)

st.subheader(f'Closing Price vs Time chart with 100MA for {user_input}')
ma100=df.Close.rolling(100).mean()
fig=plt.figure(figsize=(12,6))
plt.plot(ma100)
plt.plot(df.Close)
st.pyplot(fig)

st.subheader(f'Closing Price vs Time chart with 200MA for {user_input}')
ma100=df.Close.rolling(100).mean()
ma200=df.Close.rolling(100).mean()
fig=plt.figure(figsize=(12,6))
plt.plot(ma100,'r')
plt.plot(ma200,'g')
plt.plot(df.Close,'b')
st.pyplot(fig)

#Splitting data into training and testing 70% traing 30% testing

data_training=pd.DataFrame(df['Close'][0:int(len(df)*0.70)]) 
data_testing=pd.DataFrame(df['Close'][int(len(df)*0.70):int(len(df))])
print(data_training.shape)
print(data_testing.shape)

from sklearn.preprocessing import MinMaxScaler
scaler=MinMaxScaler(feature_range=(0,1))

data_training_array=scaler.fit_transform(data_training)


#Load my model
model=load_model('kerass_model.h5')

#Testing Part

past_100_days=data_training.tail(100)
final_df = pd.concat([past_100_days, data_testing], ignore_index=True)
input_data=scaler.fit_transform(final_df)

x_test=[]
y_test=[]
for i in range(100,input_data.shape[0]):
    x_test.append(input_data[i-100:i])
    y_test.append(input_data[i,0])
x_test,y_test=np.array(x_test),np.array(y_test)

#Making prediction
y_predicted=model.predict(x_test)

scaler=scaler.scale_

scale_factor=1/scaler[0]
y_predicted=y_predicted*scale_factor
y_test=y_test*scale_factor

#Displaying the trend Final Graph
st.subheader(f'Predictions vs Original for {user_input}')
fig2=plt.figure(figsize=(12,6))
plt.plot(y_test,'b',label='Original Price')
plt.plot(y_predicted,'r',label='Predicted Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
st.pyplot(fig2)

#Predict next Day
real_data=[input_data[len(input_data)+1-100:len(input_data+1),0]]
real_data=np.array(real_data)
real_data=np.reshape(real_data,(real_data.shape[0],real_data.shape[1],1))
#print(scaler.inverse_transform(real_data.shape[0],real_data.shape[1],1))
prediction=model.predict(real_data)
print(f"Prediction : {prediction}")
st.subheader(f'Predictions is {prediction*scale_factor}')