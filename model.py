import torch
import torch.nn as nn
import numpy as np

# -------------------------
# Modèle AutoEncoder
# -------------------------
class AutoEncoder(nn.Module):
    def __init__(self, num_items):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(num_items, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Linear(512, num_items),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


# -------------------------
# Fonction de recommandation
# -------------------------
def recommend_books(model, train_tensor, user_book_matrix, user_index, top_n=5):
    model.eval()

    with torch.no_grad():
        user_vector = train_tensor[user_index].unsqueeze(0)
        predicted_ratings = model(user_vector).squeeze().cpu().numpy()

    known_ratings = train_tensor[user_index].cpu().numpy()
    predicted_ratings[known_ratings > 0] = 0

    top_items = np.argsort(predicted_ratings)[-top_n:][::-1]
    return user_book_matrix.columns[top_items]
