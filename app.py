import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Page config
st.set_page_config(
    page_title="House Price AI",
    page_icon="🏠",
    layout="wide"
)

# Header
st.title("🏠 House Price Prediction AI")
st.write("Professional ML Web App for Real Estate Price Prediction")

st.markdown("---")

# Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Property Details")
    area = st.slider("Area (sq ft)", 1000, 15000, 5000)
    bedrooms = st.slider("Bedrooms", 1, 10, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)

with col2:
    st.subheader("Prediction Result")

    if st.button("🚀 Predict Price"):
        input_data = np.array([[area, bedrooms, bathrooms]])
        prediction = model.predict(input_data)

        st.success("Prediction Completed ✅")
        st.metric("Estimated Price", f"₹ {prediction[0]:,.0f}")

st.markdown("---")
st.caption("Built using Machine Learning | Streamlit | Python")