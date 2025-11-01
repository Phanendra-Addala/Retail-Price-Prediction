 
#Importing all necessary libraries and modules


import os
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torchvision import transforms, models
from transformers import AutoTokenizer, AutoModel
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
# image downloader from src
from src.utils import download_images  

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 16

#Defining directory for images and cache

TRAIN_IMAGE_DIR = 'images/train'
TEST_IMAGE_DIR = 'images/test'
CACHE_DIR = 'cache'
os.makedirs(TRAIN_IMAGE_DIR, exist_ok=True)
os.makedirs(TEST_IMAGE_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

#SMAPE value calculation 
def smape(y_true, y_pred):
    """
    Symmetric Mean Absolute Percentage Error
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred) / denominator
    diff[denominator == 0] = 0.0  # avoid division by zero
    return np.mean(diff) * 100

# SMAPE for loss function
class SMAPELoss(nn.Module):
    def __init__(self, eps=1e-8):
        super(SMAPELoss, self).__init__()
        self.eps = eps

    def forward(self, preds, targets):
        numerator = torch.abs(preds - targets)
        denominator = torch.clamp((torch.abs(preds) + torch.abs(targets)) / 2, min=self.eps)
        loss = numerator / denominator
        return 100 * torch.mean(loss)


#Loading efficientnet_b0
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class ImageEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        base_model = models.efficientnet_b0(pretrained=True)
        self.features = base_model.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.output_dim = base_model.classifier[1].in_features

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).squeeze(-1).squeeze(-1)
        return x

def load_image(path):
    try:
        img = Image.open(path).convert('RGB')
        return image_transform(img)
    except Exception as e:
        print(f"Error loading image {path}: {e}")
        return None

def batch_image_embeddings(image_paths, model, batch_size=64, cache_path=None, resume=True):
    start_idx = 0
    embeddings = []

    if resume and cache_path and os.path.exists(cache_path):
        embeddings = list(np.load(cache_path))
        start_idx = len(embeddings)

    model.eval()
    total_batches = (len(image_paths) + batch_size - 1) // batch_size

    for i in tqdm(range(start_idx, len(image_paths), batch_size), total=total_batches, desc="Image Embeddings"):
        batch_paths = image_paths[i:i+batch_size]
        imgs = []
        for p in batch_paths:
            img = load_image(p)
            if img is None:
                # Insert zero tensor if image missing
                imgs.append(torch.zeros(3, 224, 224))
            else:
                imgs.append(img)

        batch_tensor = torch.stack(imgs).to(DEVICE)
        with torch.no_grad():
            emb = model(batch_tensor).cpu().numpy()
        embeddings.extend(emb)

        if cache_path:
            np.save(cache_path, np.vstack(embeddings))

    return np.vstack(embeddings)

"""
Loading distilbert-base-uncased
"""
tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
text_model = AutoModel.from_pretrained('distilbert-base-uncased').to(DEVICE)

def batch_text_embeddings(texts, batch_size=64, cache_path=None, resume=True):
    start_idx = 0
    embeddings = []

    if resume and cache_path and os.path.exists(cache_path):
        embeddings = list(np.load(cache_path))
        start_idx = len(embeddings) * batch_size

    text_model.eval()
    total_batches = (len(texts) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(texts), batch_size), total=total_batches, desc="Text Embeddings"):
        batch_texts = texts[i:i+batch_size]
        inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors='pt')
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = text_model(**inputs)
            batch_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        embeddings.append(batch_emb)
        if cache_path:
            np.save(cache_path, np.vstack(embeddings))
    return np.vstack(embeddings)

#MLP regressor for final price prediction
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

#Loading training and testing datasets and image downloading

def load_data_and_download_images():
    print("Loading data...")
    train_df = pd.read_csv('/content/train.csv')
    test_df = pd.read_csv('/content/test.csv')

    print("Downloading train images...")
    download_images(train_df['image_link'], TRAIN_IMAGE_DIR)

    print("Downloading test images...")
    download_images(test_df['image_link'], TEST_IMAGE_DIR)

    train_image_paths = [os.path.join(TRAIN_IMAGE_DIR, Path(url).name) for url in train_df['image_link']]
    test_image_paths = [os.path.join(TEST_IMAGE_DIR, Path(url).name) for url in test_df['image_link']]

    return train_df, test_df, train_image_paths, test_image_paths

#Extracting text and image features and embeddings
def extract_features_with_cache(train_df, test_df, train_image_paths, test_image_paths):
    train_text_emb_path = os.path.join(CACHE_DIR, 'train_text_emb.npy')
    test_text_emb_path = os.path.join(CACHE_DIR, 'test_text_emb.npy')
    train_image_emb_path = os.path.join(CACHE_DIR, 'train_image_emb.npy')
    test_image_emb_path = os.path.join(CACHE_DIR, 'test_image_emb.npy')

    # Text embeddings caching
    if os.path.exists(train_text_emb_path) and os.path.exists(test_text_emb_path):
        print("Loading cached text embeddings...")
        train_text_emb = np.load(train_text_emb_path)
        test_text_emb = np.load(test_text_emb_path)
    else:
        print("Extracting train text embeddings...")
        train_text_emb = batch_text_embeddings(train_df['catalog_content'].tolist(), BATCH_SIZE, cache_path=os.path.join(CACHE_DIR, 'train_text_emb.npy'),
    resume=True)
        np.save(train_text_emb_path, train_text_emb)

        print("Extracting test text embeddings...")
        test_text_emb = batch_text_embeddings(test_df['catalog_content'].tolist(), BATCH_SIZE,cache_path=os.path.join(CACHE_DIR, 'test_text_emb.npy'),
    resume=True)
        np.save(test_text_emb_path, test_text_emb)

    # Image embeddings caching
    image_embedder = ImageEmbedder().to(DEVICE)
    if os.path.exists(train_image_emb_path) and os.path.exists(test_image_emb_path):
        print("Loading cached image embeddings...")
        train_image_emb = np.load(train_image_emb_path)
        test_image_emb = np.load(test_image_emb_path)
    else:
        print("Extracting train image embeddings...")
        train_image_emb = batch_image_embeddings(train_image_paths, image_embedder, BATCH_SIZE,cache_path=os.path.join(CACHE_DIR, 'train_image_emb.npy'),
                                         resume=True)
        np.save(train_image_emb_path, train_image_emb)

        print("Extracting test image embeddings...")
        test_image_emb = batch_image_embeddings(test_image_paths, image_embedder, BATCH_SIZE,cache_path=os.path.join(CACHE_DIR, 'test_image_emb.npy'),
    resume=True)
        np.save(test_image_emb_path, test_image_emb)

    return train_text_emb, test_text_emb, train_image_emb, test_image_emb

#Training the model and predicting prices for the test data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def train_and_predict(
    train_text_emb, test_text_emb, train_image_emb, test_image_emb, train_df, test_df, model_index=0
):
    print(f"\nTraining Model {model_index + 1}")

    X_train = np.hstack([train_text_emb, train_image_emb])
    X_test = np.hstack([test_text_emb, test_image_emb])
    y_train = train_df['price'].values.astype(np.float32)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_part, X_val, y_train_part, y_val = train_test_split(
        X_train_scaled, y_train, test_size=0.2, random_state=42 + model_index  # different seed
    )

    X_train_tensor = torch.tensor(X_train_part, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_part, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = MLP(X_train.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = SMAPELoss()

    best_smape = float('inf')
    best_model_path = f"checkpoint_model_{model_index+1}.pt"

    print("Training model...")
    EPOCHS = 20
    for epoch in range(EPOCHS):
        total_loss = 0
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        avg_loss = total_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_tensor.to(DEVICE)).cpu().numpy()
        val_smape = smape(y_val_tensor.numpy(), val_preds)

        print(f"Epoch {epoch+1} - Loss: {avg_loss:.4f}, Val SMAPE: {val_smape:.2f}%")

        if val_smape < best_smape:
            best_smape = val_smape
            torch.save(model.state_dict(), best_model_path)
            print("Saved best model")

    # Load best model
    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    # Predict on test set
    print("Predicting test data...")
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_test_scaled), BATCH_SIZE):
            batch = torch.tensor(X_test_scaled[i:i + BATCH_SIZE], dtype=torch.float32).to(DEVICE)
            batch_preds = model(batch).cpu().numpy()
            preds.append(batch_preds)
    preds = np.concatenate(preds)
    preds = np.clip(preds, 1e-2, None)

    return preds, best_smape


def main():
    train_df, test_df, train_image_paths, test_image_paths = load_data_and_download_images()
    train_text_emb, test_text_emb, train_image_emb, test_image_emb = extract_features_with_cache(
        train_df, test_df, train_image_paths, test_image_paths)

    all_preds = []
    smapes = []
    N_ENSEMBLE = 5  # Number of training models

    for i in range(N_ENSEMBLE):
        preds, val_smape = train_and_predict(
            train_text_emb, test_text_emb, train_image_emb, test_image_emb,
            train_df, test_df, model_index=i
        )
        all_preds.append(preds)
        smapes.append(val_smape)

    # Average predictions
    final_preds = np.mean(np.vstack(all_preds), axis=0)

    print(f"\nAverage Validation SMAPE over {N_ENSEMBLE} models: {np.mean(smapes):.2f}%")
    print(f"Best SMAPE from any model: {np.min(smapes):.2f}%")

    # Save final submission
    submission = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': final_preds})
    submission.to_csv('test_out.csv', index=False)
    print("Saved final ensemble predictions to test_out.csv")
if __name__ == "__main__":
    main()
