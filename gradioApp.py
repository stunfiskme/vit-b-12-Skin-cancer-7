import gradio as gr
import torch ,os
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from model import vit
import torchvision.models as models
from PIL import Image


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device} device")
#model
PATH = './cifar_net.pth'

# Check if file is there
if os.path.exists(PATH):
    print("✅ Model accessed successfully.")
else:
    print("❌ Failed.")

#load saved model
net = models.vit_b_16(weights=None)
net.heads = nn.Linear(net.heads.head.in_features, 7)
net.load_state_dict(torch.load(PATH, weights_only=True))

# Move model to eval mode and correct device
net.eval()
net.to(device)

transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.CenterCrop(224), 
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                     std=[0.229, 0.224, 0.225])

    ])

def predict(image):
    if image is None:
        return "No image"
    
    img = Image.fromarray(image)
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = net(img)
        _, predicted = torch.max(outputs, 1)
        predicted_idx = predicted.item()

    #Load class names from file
    class_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

    # Get the predicted class name
    predicted_class_name = class_names[predicted_idx]

    return f"Predicted Class: {predicted_class_name}"

#gradio ui
with gr.Blocks() as demo:
    gr.Markdown("Id a skin cancer")
    with gr.Row(equal_height=True):
        textbox = gr.Image(label= "Upload an Image0", type="numpy")
        button = gr.Button("Predict", variant="primary")
    label = gr.Label()

    button.click(
        predict,
        inputs=textbox,
        outputs= label
    )

demo.launch(share=True)