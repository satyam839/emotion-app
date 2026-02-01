import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords

# ---------- NLTK setup ----------
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ---------- Load vectorizer & model ----------
with open('tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

with open('log_model.pkl', 'rb') as f:
    model = pickle.load(f)

# ---------- Text preprocessing (SAME as training) ----------
def clean_text(txt):
    txt = txt.lower()

    # remove punctuation
    txt = txt.translate(str.maketrans('', '', string.punctuation))

    # remove numbers
    txt = ''.join([i for i in txt if not i.isdigit()])

    # remove emojis / non-ascii
    txt = ''.join([i for i in txt if i.isascii()])

    # remove stopwords
    words = txt.split()
    words = [w for w in words if w not in stop_words]

    return ' '.join(words)

# ---------- Emotion mapping (IMPORTANT) ----------
# Ye order wahi hona chahiye jo training time pe tha
emotion_map = {
    0: "Sadness 😢",
    1: "Joy 😄",
    2: "Love ❤️",
    3: "Anger 😡",
    4: "Fear 😨",
    5: "Surprise 😲"
}

# ---------- Streamlit UI ----------
st.set_page_config(page_title="Emotion Detection", page_icon="😊")

st.title("😊 Emotion Detection App")
st.write("Enter a sentence and I will predict the emotion.")

user_input = st.text_area("Enter your text here:")

if st.button("Predict Emotion"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned_text = clean_text(user_input)
        vectorized_text = vectorizer.transform([cleaned_text])
        prediction = model.predict(vectorized_text)[0]

        st.success(f"**Predicted Emotion:** {emotion_map[prediction]}")
