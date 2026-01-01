import streamlit as st
import torch
import numpy as np
import pandas as pd
from model import AutoEncoder, recommend_books

# -------------------------------
# 0️⃣ Configuration page
# -------------------------------
st.set_page_config(page_title="Recommandation de livres", layout="wide")
st.title("📚 Système de recommandation de livres")

# -------------------------------
# 1️⃣ Charger la matrice et les IDs
# -------------------------------
user_book_matrix = np.load("user_book_matrix.npy")
user_ids = np.load("user_ids.npy", allow_pickle=True)
book_ids = np.load("book_ids.npy", allow_pickle=True)

user_book_matrix = pd.DataFrame(user_book_matrix, index=user_ids, columns=book_ids)

# -------------------------------
# 2️⃣ Charger les informations des livres
# -------------------------------
books_df = pd.read_csv("Books.csv", low_memory=False)  # ton fichier CSV
books_df = books_df.set_index("ISBN")  # index = ISBN

# -------------------------------
# 3️⃣ Charger le modèle
# -------------------------------
num_items = user_book_matrix.shape[1]
model = AutoEncoder(num_items)
model.load_state_dict(torch.load("autoencoder.pth"))
model.eval()

# -------------------------------
# 4️⃣ Sélection utilisateur
# -------------------------------
selected_user = st.selectbox("Choisir un utilisateur", user_ids)

# -------------------------------
# 5️⃣ Bouton Recommander
# -------------------------------
if st.button("Recommander"):

    user_index = list(user_ids).index(selected_user)

    recommendations = recommend_books(
        model,
        torch.FloatTensor(user_book_matrix.values),
        user_book_matrix,
        user_index,
        top_n=6  # 6 livres pour un affichage sympa
    )

    st.subheader("📖 Livres recommandés pour l'utilisateur")

    # -------------------------------
    # 6️⃣ Affichage avec images en 2 colonnes
    # -------------------------------
    cols = st.columns(2)

    for i, isbn in enumerate(recommendations):
        col = cols[i % 2]

        # Convertir ISBN en string pour la recherche
        isbn_str = str(isbn)
        
        # Essayer de trouver l'ISBN dans le DataFrame (en string)
        if isbn_str in books_df.index.astype(str):
            # Trouver l'index exact (peut être différent en type)
            matching_index = books_df.index[books_df.index.astype(str) == isbn_str][0]
            title = books_df.loc[matching_index, "Book-Title"]
            
            # Essayer Image-URL-M (moyenne), sinon Image-URL-L (grande), sinon Image-URL-S (petite)
            img_url = None
            for url_col in ["Image-URL-M", "Image-URL-L", "Image-URL-S"]:
                if url_col in books_df.columns:
                    url_val = books_df.loc[matching_index, url_col]
                    if pd.notna(url_val) and str(url_val).strip() != "":
                        img_url = str(url_val)
                        break
            
            col.markdown(f"**{i+1}. {title}**")
            col.caption(f"ISBN: {isbn_str}")
            if img_url:
                try:
                    col.image(img_url, width=120)
                except:
                    col.write("(image non disponible)")
            else:
                col.write("(image non disponible)")
        else:
            col.markdown(f"**{i+1}. Livre recommandé**")
            col.caption(f"ISBN: {isbn_str}")
            col.info("ℹ️ Informations non disponibles dans la base de données")
