import streamlit as st
from chatbot import ChatBot

st.set_page_config(page_title="PyBot", page_icon="🤖")
st.title("🤖 PyBot : Assistant Python & Génie Logiciel")
st.caption("Pose ta question en français ou en anglais.")

if "bot" not in st.session_state:
    st.session_state.bot = ChatBot.from_json()
if "messages" not in st.session_state:
    st.session_state.messages = []

# Barre latérale avec les sujets disponibles et un bouton Reset
with st.sidebar:
    st.header("Sujets disponibles")
    for tag, desc in st.session_state.bot.topics():
        st.markdown(f"- **{tag}** : {desc}" if desc else f"- **{tag}**")
    if st.button("Effacer la conversation"):
        st.session_state.bot.reset()
        st.session_state.messages = []
        st.rerun()

# Affichage de l'historique
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# Zone de saisie
if prompt := st.chat_input("Pose ta question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    response = st.session_state.bot.respond(prompt)
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.chat_message("assistant").write(response)