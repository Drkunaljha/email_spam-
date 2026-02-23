import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

st.set_page_config(page_title="Email Classifier App", layout="centered")
st.title("📩 Smart Email Classifier")

# Different dataset
messages = [
    "Congratulations! You have won a lottery",
    "Let's schedule the client presentation",
    "Get cash bonus instantly",
    "Team meeting postponed to Friday",
    "Exclusive discount available today only",
    "Please review the attached document"
]

tags = [1, 0, 1, 0, 1, 0]  # 1 = Spam, 0 = Genuine

vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(messages)

classifier = LinearSVC()
classifier.fit(X, tags)

st.subheader("✍️ Type Your Email Below")
user_input = st.text_area("Enter your message here")

if st.button("Analyze Message"):
    if user_input.strip() == "":
        st.error("⚠️ Message field cannot be empty!")
    else:
        transformed_msg = vectorizer.transform([user_input])
        result = classifier.predict(transformed_msg)[0]
        
        if result == 1:
            st.error("🚨 Alert! This message looks like SPAM.")
        else:
            st.success("✅ Safe Message. No spam detected.")
