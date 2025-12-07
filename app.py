import os 
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st
from PIL import Image
import torchvision.transforms as transforms

idx2label = {
    0: "cbb",
    1: "cbsd",
    2: "cgm",
    3: "cmd",
    4: "healthy"
}

class LeNetClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels = 3, out_channels=6, kernel_size=5, padding="same"
        )
        self.avgpool1 = nn.AvgPool2d(kernel_size=2)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.avgpool2 = nn.AvgPool2d(kernel_size=2)
        self.flatten = nn.Flatten()
        self.fc_1 = nn.Linear(16 * 35 * 35, 120)
        self.fc_2 = nn.Linear(120, 84)
        self.dropout = nn.Dropout(0.5)
        self.fc_3 = nn.Linear(84, num_classes)
    
    def forward(self, x):
        activation = self.conv1(x)
        activation = self.avgpool1(activation)
        activation = F.relu(activation)

        activation = self.conv2(activation)
        activation = self.avgpool2(activation)
        activation = F.relu(activation)

        activation = self.flatten(activation)
        activation = self.fc_1(activation)
        activation = self.fc_2(activation)
        activation = self.dropout(activation)
        outputs = self.fc_3(activation)
        return outputs
    
@st.cache_resource
def load_model():
    model = LeNetClassifier(num_classes=5)
    model.load_state_dict(torch.load("model.pt", weights_only=True, map_location="cpu"))
    model.eval()
    return model
model = load_model()

def inference(image, model):
    img_size = 150
    img_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    
    ])
    image = img_transform(image).unsqueeze(0)
    with torch.no_grad():
        prediction = model(image)
    probs = nn.Softmax(dim=1)(prediction)
    p_max, y_hat = torch.max(probs.data, 1)
    return p_max.item()*100, y_hat.item()

def main():
    st.title('Cassava Leaf Disease Classfication')
    st.subheader('Model: LeNet. Dataset: Cassava Leaf Disase')
    option = st.selectbox('How would you like to give the input?', ('Upload Image File', 'Run Example Image'))
    if option == "Upload Image File":
        file = st.file_uploader("Please upload an image", type=["jpg", "png"])
        if file is not None:
          image = Image.open(file)
          p, idx = inference(image, model)
          label = idx2label[idx]
          st.image(image)
          st.success(f"The uploaded image is of the {label} with {p:.2f} % probability.") 

    elif option == "Run Example Image":
      image = Image.open('demo_cbsd.jpg')
      p, idx = inference(image, model)
      label = idx2label[idx]
      st.image(image)
      st.success(f"The image is of the {label} with {p:.2f} % probability.") 

if __name__ == '__main__':
    main() 

