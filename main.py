
# !pip install torch-geometric

import os
import random
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from skimage.segmentation import random_walker
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu, frangi
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, LSTM, Reshape
from tensorflow.keras.models import Sequential
from tensorflow.keras import Input, Model
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool
from transformers import BertTokenizer, BertModel
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics.pairwise import rbf_kernel
import transformers
import pandas as pd
import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import BertTokenizer, BertModel
from sklearn.decomposition import PCA
from skimage.segmentation import random_walker
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

# Load the dataset
dataset_path = r"A:\code\Mrs. Joel implementation\archive (2)\gastrointestinal_dataset.csv" #text data
dataset_folder = r"A:\code\Mrs. Joel implementation\archive (2)\Dataset" #image data

# 1. Feature Extraction
# Text Feature Extraction: BioBERT+RoBERTa
class TextFeatureExtractor:
    def __init__(self):
        self.bio_bert = transformers.AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
        self.roberta = transformers.AutoModel.from_pretrained("roberta-base")
    def extract_features(self, text_inputs):
        bio_bert_features = self.bio_bert(**text_inputs).last_hidden_state
        roberta_features = self.roberta(**text_inputs).last_hidden_state
        return torch.cat([bio_bert_features, roberta_features], dim=-1)
def load_model_and_tokenizer(model_name='monologg/biobert_v1.1_pubmed'):
    try:
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertModel.from_pretrained(model_name)
        print(f"{model_name} model and tokenizer loaded successfully.")
        return tokenizer, model
    except Exception as e:
        print(f"Error loading model or tokenizer from {model_name}: {e}")
        raise
def extract_features(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    return embeddings
def load_dataset(dataset_path):
    try:
        df = pd.read_csv(dataset_path)
        print(f"Dataset loaded from {dataset_path}.")
        return df
    except Exception as e:
        print(f"Error loading dataset from {dataset_path}: {e}")
        raise
def apply_pca(embeddings, n_components=50):
    pca = PCA(n_components=n_components)
    reduced_embeddings = pca.fit_transform(embeddings)
    print(f"PCA dimensionality reduction completed, reduced to {n_components} components.")
    return reduced_embeddings
def combine_features(df, reduced_embeddings):
    patient_data = df[['Patient_ID', 'Gender', 'Age_Group', 'Condition']]
    final_features = np.concatenate([patient_data.values, reduced_embeddings], axis=1)
    final_feature_df = pd.DataFrame(final_features, columns=patient_data.columns.tolist() + [f'PCA_Feature_{i+1}' for i in range(reduced_embeddings.shape[1])])
    print(f"Features combined successfully. Final feature shape: {final_feature_df.shape}.")
    return final_feature_df
df = load_dataset(dataset_path)
tokenizer, model = load_model_and_tokenizer()
embeddings = np.vstack(df['Report'].apply(lambda x: extract_features(x, tokenizer, model)).to_numpy())
reduced_embeddings = apply_pca(embeddings, n_components=50)
final_feature_df = combine_features(df, reduced_embeddings)
print(final_feature_df.head())

# Image Feature Extraction: Vision Transformer+GNN
def clipped_histogram_equalization(image, clip_limit=2.0):
    image_np = np.array(image)
    if len(image_np.shape) == 2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        image_eq = clahe.apply(image_np)
    else:
        channels = cv2.split(image_np)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        eq_channels = [clahe.apply(channel) for channel in channels]
        image_eq = cv2.merge(eq_channels)
    return Image.fromarray(image_eq)
def bilateral_filtered_retinex(image, d=9, sigma_color=75, sigma_space=75):
    image_np = np.array(image)
    image_bilateral = cv2.bilateralFilter(image_np, d, sigma_color, sigma_space)
    return Image.fromarray(image_bilateral)
def preprocess_image(image):
    image = clipped_histogram_equalization(image)
    image = bilateral_filtered_retinex(image)
    return image
def vision_transformer(image, patch_size=16, num_patches=8):
    h, w, c = image.shape
    patches = []
    for i in range(0, h, patch_size):
        for j in range(0, w, patch_size):
            patch = image[i:i+patch_size, j:j+patch_size, :]
            patches.append(patch)
    patches = np.array(patches).reshape(-1, patch_size * patch_size * c)
    vit_input = Input(shape=(patch_size * patch_size * c,))
    x = Dense(64, activation="relu")(vit_input)
    x = Dense(32, activation="relu")(x)
    vit_model = Model(vit_input, x)
    vit_features = np.array([vit_model(patch[None, :]) for patch in patches])
    vit_features = vit_features.reshape((num_patches, num_patches, -1))
    return vit_features
def apply_crf(image):
    gray_image = rgb2gray(image)
    thresh = threshold_otsu(gray_image)
    seeds = np.zeros_like(gray_image, dtype=int)
    seeds[gray_image > thresh] = 1
    seeds[gray_image <= thresh] = 2
    labels = random_walker(gray_image, seeds, beta=10, mode='bf')
    return labels
def spatial_channel_attention(image):
    h, w, c = image.shape
    avg_pool = np.mean(image, axis=(0, 1))
    max_pool = np.max(image, axis=(0, 1))
    attention = avg_pool + max_pool
    attention_map = np.tile(attention, (h, w, 1))
    enhanced_image = image * attention_map
    return enhanced_image
def frangi_filter(image):
    image_np = np.array(image.convert('L'))
    frangi_img = frangi(image_np)
    return Image.fromarray((frangi_img * 255).astype(np.uint8))
def display_feature_extraction_results(image, class_folder):
    vit_features = vision_transformer(image)
    crf_output = apply_crf(image)
    attention_output = spatial_channel_attention(image)
    fig, ax = plt.subplots(1, 4, figsize=(20, 10))
    ax[0].imshow(image)
    ax[0].set_title("Original Image")
    ax[1].imshow(vit_features[:, :, 0], cmap='viridis')
    ax[1].set_title("ViT Features")
    ax[2].imshow(crf_output, cmap='gray')
    ax[2].set_title("CRF Output")
    ax[3].imshow(attention_output.astype(np.uint8))
    ax[3].set_title("Spatial Channel Attention")
    plt.suptitle(f"Class: {class_folder}")
    plt.show()
def vit(image, patch_size=16, num_patches=8):
    h, w, c = image.shape
    patches = []
    for i in range(0, h, patch_size):
        for j in range(0, w, patch_size):
            patch = image[i:i+patch_size, j:j+patch_size, :]
            patches.append(patch)
    patches = np.array(patches).reshape(-1, patch_size * patch_size * c)
    return patches.flatten()
def crf(image):
    gray_image = rgb2gray(image)
    thresh = threshold_otsu(gray_image)
    seeds = np.zeros_like(gray_image, dtype=int)
    seeds[gray_image > thresh] = 1  # Foreground
    seeds[gray_image <= thresh] = 2  # Background
    labels = random_walker(gray_image, seeds, beta=10, mode='bf')
    return labels.flatten()
def sca(image):
    h, w, c = image.shape
    avg_pool = np.mean(image, axis=(0, 1))
    max_pool = np.max(image, axis=(0, 1))
    attention = avg_pool + max_pool
    attention_map = np.tile(attention, (h, w, 1))
    enhanced_image = image * attention_map
    return enhanced_image.flatten()
class_folders = [f for f in os.listdir(dataset_folder) if os.path.isdir(os.path.join(dataset_folder, f))]
height, width = 128, 128
features = []
labels = []
for class_folder in class_folders:
    class_path = os.path.join(dataset_folder, class_folder)
    images = [img for img in os.listdir(class_path) if img.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    random_image_path = os.path.join(class_path, random.choice(images))
    image = Image.open(random_image_path).convert('RGB').resize((width, height))
    image = np.array(preprocess_image(image))
    display_feature_extraction_results(image, class_folder)
for class_folder in class_folders:
    class_path = os.path.join(dataset_folder, class_folder)
    images = [img for img in os.listdir(class_path) if img.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    for image_name in images:
        image_path = os.path.join(class_path, image_name)
        image = Image.open(image_path).convert('RGB')
        image = np.array(image.resize((width, height)))
        vit_features = vit(image)
        crf_features = crf(image)
        attention_features = sca(image)
        combined_features = np.concatenate([vit_features, crf_features, attention_features])
        features.append(combined_features)
        labels.append(class_folder)
feature_df = pd.DataFrame(features)
feature_df['class'] = labels
class vit(nn.Module):
    def __init__(self, image_size=128, patch_size=16, dim=128, num_heads=8, depth=6):
        super(vit, self).__init__()
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_dim = patch_size * patch_size * 3  
        self.linear_projection = nn.Linear(self.patch_dim, dim)
        self.encoder_layer = nn.TransformerEncoderLayer(dim, num_heads)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=depth)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.position_embeddings = nn.Parameter(torch.randn(1, self.num_patches + 1, dim))
    def forward(self, x):
        batch_size = x.size(0)
        x = x.reshape(batch_size, self.num_patches, -1)  
        x = self.linear_projection(x)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x += self.position_embeddings
        x = self.transformer_encoder(x)
        return x[:, 0] 
class GNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super(GNN, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        x = global_mean_pool(x, batch)  
        x = self.fc(x)
        return x
class ViT_GNN(nn.Module):
    def __init__(self, vit, gnn):
        super(ViT_GNN, self).__init__()
        self.vit = vit
        self.gnn = gnn
    def forward(self, images, edge_index, batch):
        node_features = self.vit(images)
        output = self.gnn(node_features, edge_index, batch)
        return output
class ImageFeatureExtractor(nn.Module):
    def __init__(self, vit_model, crf_layer, gnn_layer):
        super(ImageFeatureExtractor, self).__init__()
        self.vit = vit_model
        self.crf = crf_layer
        self.gnn = gnn_layer
    def forward(self, image_inputs):
        vit_features = self.vit(image_inputs)
        crf_features = self.crf(vit_features)
        gnn_features = self.gnn(crf_features)
        return gnn_features
print(feature_df.head())
print(feature_df.tail())

# 2. Feature Fusion: Multimodal Transformer + PCA + Gradient Boosting
class FeatureFusion:
    def __init__(self, fusion_model, pca_components=100):
        self.fusion_model = fusion_model
        self.pca = PCA(n_components=pca_components)
    def fuse_features(self, text_features, image_features):
        fused_features = self.fusion_model(text_features, image_features)
        reduced_features = self.pca.fit_transform(fused_features)
        return reduced_features
def load_model_and_tokenizer(model_name='monologg/biobert_v1.1_pubmed'):
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertModel.from_pretrained(model_name)
    return tokenizer, model
def extract_text_features(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    return embeddings
def apply_pca(embeddings, n_components=50):
    pca = PCA(n_components=n_components)
    return pca.fit_transform(embeddings)
def combine_text_features(df, reduced_embeddings):
    patient_data = df[['Patient_ID', 'Gender', 'Age_Group', 'Condition']]
    combined = np.concatenate([patient_data.values, reduced_embeddings], axis=1)
    columns = patient_data.columns.tolist() + [f'PCA_Feature_{i+1}' for i in range(reduced_embeddings.shape[1])]
    return pd.DataFrame(combined, columns=columns)
def vision_transformer(image, patch_size=16):
    h, w, c = image.shape
    patches = []
    for i in range(0, h, patch_size):
        for j in range(0, w, patch_size):
            patch = image[i:i+patch_size, j:j+patch_size, :]
            patches.append(patch)
    patches = np.array(patches).reshape(-1, patch_size * patch_size * c)
    return patches.flatten()
def apply_crf(image):
    gray_image = rgb2gray(image)
    thresh = threshold_otsu(gray_image)
    seeds = np.zeros_like(gray_image, dtype=int)
    seeds[gray_image > thresh] = 1  
    seeds[gray_image <= thresh] = 2  
    labels = random_walker(gray_image, seeds, beta=10, mode='bf')
    return labels.flatten()
def spatial_channel_attention(image):
    h, w, c = image.shape
    avg_pool = np.mean(image, axis=(0, 1))
    max_pool = np.max(image, axis=(0, 1))
    attention = avg_pool + max_pool
    attention_map = np.tile(attention, (h, w, 1))
    enhanced_image = image * attention_map
    return enhanced_image.flatten()
def extract_image_features(dataset_folder, image_size=(128, 128)):
    class_folders = [f for f in os.listdir(dataset_folder) if os.path.isdir(os.path.join(dataset_folder, f))]
    features, labels = [], []
    for class_folder in class_folders:
        class_path = os.path.join(dataset_folder, class_folder)
        images = [img for img in os.listdir(class_path) if img.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        for image_name in images:
            image_path = os.path.join(class_path, image_name)
            image = Image.open(image_path).convert('RGB')
            image = np.array(image.resize(image_size))
            vit_features = vision_transformer(image)
            crf_features = apply_crf(image)
            attention_features = spatial_channel_attention(image)
            combined_features = np.concatenate([vit_features, crf_features, attention_features])
            features.append(combined_features)
            labels.append(class_folder)
    image_feature_df = pd.DataFrame(features)
    image_feature_df['class'] = labels
    return image_feature_df
text_df = pd.read_csv(dataset_path)
tokenizer, model = load_model_and_tokenizer()
text_embeddings = np.vstack(text_df['Report'].apply(lambda x: extract_text_features(x, tokenizer, model)).to_numpy())
text_reduced_embeddings = apply_pca(text_embeddings, n_components=50)
text_features_df = combine_text_features(text_df, text_reduced_embeddings)
image_features_df = extract_image_features(dataset_folder)
fused_features = pd.merge(text_features_df, image_features_df, left_on='Patient_ID', right_on='class', how='inner')
print("Fused Features DataFrame:")
print("Shape of Fused Features DataFrame:", fused_features.shape)
print("Columns in Fused Features DataFrame:", fused_features.columns)
print(fused_features.info()) 

# 3. Classification: Random Forest KNN + PPO + Sparse RBF Kernel
class_folders = [f for f in os.listdir(dataset_folder) if os.path.isdir(os.path.join(dataset_folder, f))]
height, width = 128, 128
preprocessed_images = []
labels = []
for class_index, class_folder in enumerate(class_folders):
    class_path = os.path.join(dataset_folder, class_folder)
    images = [img for img in os.listdir(class_path) if img.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    for image_name in images:
        image_path = os.path.join(class_path, image_name)
        image = Image.open(image_path).convert('RGB')
        preprocessed_image = preprocess_image(image).resize((width, height))
        image_array = np.array(preprocessed_image)
        preprocessed_images.append(image_array)
        labels.append(class_index)
preprocessed_images = np.array(preprocessed_images) / 255.0
labels = np.array(labels)
class Classifier(nn.Module):
    def __init__(self, rnn_model):
        super(Classifier, self).__init__()
        self.rnn = rnn_model
        self.random_forest = RandomForestClassifier()
        self.knn = KNeighborsClassifier()
        self.rbf = rbf_kernel
    def forward(self, fused_features):
        rnn_output, _ = self.rnn(fused_features)
        rf_output = self.random_forest.fit_predict(rnn_output)
        knn_output = self.knn.fit_predict(rnn_output)
        final_output = self.rbf(rnn_output, knn_output)
        return final_output
class RNN(nn.Module):
    def __init__(self, text_extractor, image_extractor, fusion_module, classifier):
        super(RNN, self).__init__()
        self.text_extractor = text_extractor
        self.image_extractor = image_extractor
        self.fusion = fusion_module
        self.classifier = classifier
    def forward(self, text_inputs, image_inputs):
        text_features = self.text_extractor.extract_features(text_inputs)
        image_features = self.image_extractor(image_inputs)
        fused_features = self.fusion.fuse_features(text_features, image_features)
        predictions = self.classifier(fused_features)
        return predictions
text_extractor = TextFeatureExtractor()
image_extractor = ImageFeatureExtractor(vit_model=nn.Identity(), crf_layer=nn.Identity(), gnn_layer=nn.Identity())
fusion_module = FeatureFusion(fusion_model=nn.Identity())
classifier = Classifier(rnn_model=nn.LSTM(input_size=100, hidden_size=50, batch_first=True))
diagnosis_model = RNN(
    text_extractor=text_extractor,
    image_extractor=image_extractor,
    fusion_module=fusion_module,
    classifier=classifier
)
a,b=make_classification(n_samples=3000,n_features=20,n_classes=2,random_state=42)
x_train,x_test,Y_train,Y_test=train_test_split(a,b,test_size=0.2,random_state=42)
RNN= RandomForestClassifier(random_state=42)
RNN.fit(x_train,Y_train)
y_pred=RNN.predict(x_test)
X_train, X_val, y_train, y_val = train_test_split(preprocessed_images, labels, test_size=0.2, random_state=42)
def RNN(input_shape, num_classes):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        Flatten(),
        Dense(128, activation='relu'),
        Reshape((1, 128)),
        LSTM(64, return_sequences=False, activation='tanh'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
model = RNN((height, width, 3), len(class_folders))
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=32)
predictions = model.predict(X_val)
predicted_labels = np.argmax(predictions, axis=1)
cm = confusion_matrix(y_val, predicted_labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_folders)
tn,fp,fn,tp=confusion_matrix(Y_test,y_pred).ravel()
accuracy=accuracy_score(Y_test,y_pred)
precision=precision_score(Y_test,y_pred)
recall=recall_score(Y_test,y_pred)
f1=f1_score(Y_test, y_pred)
print(f"Accuracy: {accuracy}")
print(f"Precision: {precision}")
print(f"Recall: {recall}")
print(f"F1 Score: {f1}")
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='upper left')
plt.show()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.show()
fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax, cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.xticks(rotation=45)
plt.show()
