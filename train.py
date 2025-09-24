import torch
import os
import torch.optim as optim
import torch.nn as nn
from model import vit
from DataLoaders import train_dataloader , validation_dataloader
from tqdm import tqdm
from earlyStopping import EarlyStopping

# Freeze all layers
for param in vit.parameters():
    param.requires_grad = False

# Replace the classifier head
vit.heads = nn.Linear(vit.heads.head.in_features, 7)  

# Only the new head's parameters will be trainable
for param in vit.heads.parameters():
    param.requires_grad = True

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(vit.heads.parameters(), lr=0.001, momentum=0.9)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
vit.to(device)
print(next(vit.parameters()).device)  # should say: cuda:0
#stop training if model isnt improving 
early_stopping = EarlyStopping(patience=5, delta=0.01, verbose=True)
# Training loop (simplified example)
EPOCHS = 10
for epoch in range(EPOCHS):
    vit.train()
    correct = 0
    total = 0
    running_loss = 0.0
    pbar = tqdm(
        train_dataloader,
        desc=f"Epoch {epoch+1}/{EPOCHS}",
        unit="batch",
    )
    for i, data in enumerate(pbar, start=0):
        inputs, labels = data
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = vit(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    # print acc
        predicted = torch.argmax(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix({
            "loss": running_loss / (i + 1),
            "acc": 100. * correct / total
        })
    #Validation 
    vit.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        pbar = tqdm(validation_dataloader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]", unit="batch")
        for i, data in enumerate(pbar, start=0):
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = vit(inputs)
            loss = criterion(outputs, labels) 
            val_loss += loss.item()

            #acc
            predicted = torch.argmax(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix({
            "Val_loss": val_loss / (i + 1),
            "acc": 100. * correct / total
            })

        #early stop if not learning
    avg_val_loss = val_loss / len(validation_dataloader)
    early_stopping(avg_val_loss, vit)
    if early_stopping.early_stop:
        print("Early stopping")
        break

print('Finished Training')

#save transformer
PATH = './cifar_net.pth'
torch.save(vit.state_dict(), PATH)
# Check if file was created
if os.path.exists(PATH):
    print("✅ Model saved successfully.")
else:
    print("❌ Save failed.")

