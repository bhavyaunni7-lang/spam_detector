import streamlit as st
import pandas as pd
import base64
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

def set_bg(image_file):
    with open(image_file, "rb") as file:
        encoded = base64.b64encode(file.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


set_bg("background.jpg")


data = {
    "message":[
        "Win a free iphone now",
        "Call me tomorrow",
        "You won a lottery claim prize",
        "Let's meet for lunch",
        "Happy Birthday",
        "Hi how are you",
        "Congratulations you won money",
        "Click the link to claim reward",
        "Free entry in contest",
        "Are you coming today"
    ],

    "label":[1,0,1,0,0,0,1,1,1,0]
}

df = pd.DataFrame(data)

X = df["message"]
y = df["label"]


vectorizer = TfidfVectorizer()

X_vec = vectorizer.fit_transform(X)


model = MultinomialNB()

model.fit(X_vec,y)

st.title("📩 Spam Message Detector")

msg = st.text_input("Enter Message")


if st.button("Predict"):

    msg_vec = vectorizer.transform([msg])

    pred = model.predict(msg_vec)

    if pred[0] == 1:

        st.error("⚠ Spam Message")

    else:

        st.success("✅ Normal Message")