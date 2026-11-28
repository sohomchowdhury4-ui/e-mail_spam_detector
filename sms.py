import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
nltk.download('punkt')
nltk.download('punkt_tab')

ps = PorterStemmer()
# 1. preprocess
def transform_text(text):
  text = text.lower()
  text = nltk.word_tokenize(text)
  x =[]
  for i in text:
    if i.isalnum():
      x.append(i)
  text =x[:]
  x.clear()
  for i in text:
    if i not in stopwords.words('english') and i not in string.punctuation:
      x.append(i)
  text = x[:]
  x.clear()
  for i in text:
    x.append(ps.stem(i))
  return ' '.join(x)


st.title('Email/SMS Spam Classifier')
input_sms = st.text_input('Enter the message')

if st.button('Predict'):
    transform_sms = transform_text(input_sms)
    # 2. vectorize

    tfidf = pickle.load(open('vectorizer.pkl','rb'))
    vector_input = tfidf.transform([transform_sms])

    # 3. predict
    model = pickle.load(open('model.pkl', 'rb'))
    result = model.predict(vector_input)[0]

    # 4. display
    if result == 1:
        st.header('Spam')   
    else:
        st.header('Not spam')
