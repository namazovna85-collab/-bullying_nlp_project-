import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------
# 1. ТӘЖІРИБЕЛІК ДЕРЕКТЕР ЖИНАҒЫ (DATASET)
# ---------------------------------------------------------
# Жобаны көрсету үшін дайындалған қазақша-орысша мәтіндер үлгісі
data = {
    'text': [
        "Сәлем, бүгін сабақ сағат нешеде басталады?",
        "Сен өте ақылдысың, жарайсың!",
        "Сен ақымақсың, ештеңе білмейсің, мектепке келме!",
        "Ты урод, мы тебя после уроков избьем!",
        "Давай вместе сделаем домашнее задание",
        "Сені ешкім ұнатпайды, топтан шығып кет!",
        "Жобаны өте жақсы қорғап шықтың!",
        "Ты никчемный, тебе никто не поможет, удались из сети",
        "Бүгін дене шынықтыру сабағы болады ма?",
        "Сеңі соғамыз, ақшаңды дайындап қой"
    ],
    'label': [
        "Қауіпсіз", 
        "Қауіпсіз", 
        "Буллинг (Вербальды)", 
        "Кибербуллинг/Қорқыту", 
        "Қауіпсіз", 
        "Кибербуллинг/Қорқыту", 
        "Қауіпсіз", 
        "Кибербуллинг/Қорқыту", 
        "Қауіпсіз", 
        "Буллинг (Вербальды)"
    ]
}

df = pd.DataFrame(data)

# ---------------------------------------------------------
# 2. NLP МОДЕЛІН ОҚЫТУ (Pipeline: TF-IDF + LogisticRegression)
# ---------------------------------------------------------
@st.cache_resource
def train_model():
    model = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
        ('clf', LogisticRegression())
    ])
    model.fit(df['text'], df['label'])
    return model

model = train_model()

# ---------------------------------------------------------
# 3. STREAMLIT ВЕБ-ИНТЕРФЕЙСІ (Жобаны қорғауға арналған)
# ---------------------------------------------------------
st.set_page_config(page_title="NLP Буллинг Анықтау Агенті", layout="wide")

st.title("🛡️ Мектептегі буллинг пен кибербуллингті NLP арқылы анықтау жүйесі")
st.write("Бұл жүйе табиғи тілді өңдеу (NLP) және машиналық оқыту алгоритмдерін қолданып, оқушылар арасындағы қауіпті сөздер мен қорқытуларды анықтайды.")

st.markdown("---")

# Екі бағанды орналастыру
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🔍 Мәтінді тексеру")
    user_input = st.text_area("Оқушының хабарламасын немесе пікірін енгізіңіз:", 
                              placeholder="Мысалы: Сен бізге керек емессің, бұл топтан шық...", 
                              height=120)
    
    if st.button("Анықтау және Талдау"):
        if user_input.strip() != "":
            # Болжам жасау
            prediction = model.predict([user_input])[0]
            probs = model.predict_proba([user_input])[0]
            classes = model.classes_
            
            st.markdown("### Талдау нәтижесі:")
            if prediction == "Қауіпсіз":
                st.success(f"✅ Нәтиже: **{prediction}**")
            elif prediction == "Буллинг (Вербальды)":
                st.warning(f"⚠️ Нәтиже: **{prediction}**")
            else:
                st.error(f"🚨 Нәтиже: **{prediction}**")
            
            # Ықтималдық аналитикасы
            st.write("**Әр класс бойынша ықтималдық:**")
            prob_df = pd.DataFrame({'Класс': classes, 'Ықтималдық (%)': np.round(probs * 100, 2)})
            st.dataframe(prob_df, hide_index=True)
            
        else:
            st.info("Өтініш, тексеру үшін мәтін енгізіңіз.")

with col2:
    st.subheader("📊 Жоба статистикасы мен деректер визуализациясы")
    
    # Кластардың үлесін көрсететін диаграмма
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x='label', palette='Set2', ax=ax)
    ax.set_title("Оқу жинағындағы мәтіндердің үлесі")
    ax.set_xlabel("Категория")
    ax.set_ylabel("Саны")
    plt.xticks(rotation=15)
    st.pyplot(fig)

st.markdown("---")

# Деректер базасын көрсету
with st.expander("📁 Оқытуға қолданылған базаны көру (Dataset)"):
    st.table(df)