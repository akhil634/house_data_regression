import pickle
import streamlit as st
import numpy as np
with open("house.pkl","rb") as obj1:
    data=pickle.load(obj1)
# Load k_means model
with open("k_means.pkl", "rb") as obj2:
    k_means = pickle.load(obj2)
st.title("house price predictor")  
def yes_no(res):
    if res=="Yes":
        return 1
    else:
        return 0  
st.write("hi there please fill this following datailes")
bedrooms=st.number_input("bedrooms",1,60)
bathrooms=st.number_input("bathrooms",1,20)
sqft_living=st.slider("sqft_living",100,14000)
sqft_lot=st.slider("sqft_lot",100,17000)
floors=st.number_input("no of floors",1,4)
waterfront=st.selectbox("waterfront yes/no",["yes","no"])
waterfront=yes_no(waterfront)
view = st.slider("Rate its view:", 1, 5, 3)
st.write("Your rating:", "⭐" * view)
condition = st.slider("Rate its condition:", 1, 5, 3)
st.write("Your rating:", "⭐" * condition)
grade = st.slider("grade",1,13)
sqft_above=st.slider("The sqft above the house",100,14000)
sqft_basement=st.slider("the basemant in the house",100,14000)
yr_built=st.number_input("year its was built",1700,2015)
renovated = st.selectbox("Renovated yes/no", ["Yes", "No"])
renovated = yes_no(renovated)
lat = st.number_input("give a rough latitude of the house", format="%.6f")
long = st.number_input("give a rough longitude of the house", format="%.6f")
lat_cluster = None
if lat != 0 and long != 0:
    try:
        lat_cluster = k_means['kmeans'].predict([[lat, long]])[0]
        st.write(f"Cluster: {lat_cluster}")
    except Exception as e:
        st.error(f"Prediction error: {e}")
if st.button("predict"):
    if lat_cluster is None:
        st.error("Please enter valid latitude and longitude to get cluster.")
    else:
        a = np.array([[bedrooms, bathrooms, sqft_living, floors, waterfront, view, condition, grade, sqft_above, sqft_basement, yr_built, renovated]])
        b = np.hstack((a, data['onehot'].transform([[lat_cluster]])))
        # test = data['scaler'].transform(b)
        res = data['model'].predict(b)[0]
        if res<0:
            st.success(0)
        else:
            st.success(f"Predicted house price: {res}")
            st.balloons()
else:
    st.write("Click the button to predict the house price.")

