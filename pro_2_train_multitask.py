import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

print("Loading Multi-Task dataset...")
data = np.load("multitask_dataset.npz")
images = data["images"]
actions = data["actions"]
commands = data["commands"]

images_tensor = torch.tensor(images, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
actions_tensor = torch.tensor(actions, dtype=torch.float32)

# 3 കമാൻഡുകൾക്കും വേണ്ട വാക്കുകൾ ഉൾപ്പെടുത്തിയ Vocabulary
vocab = {
    "<pad>": 0, "pick": 1, "and": 2, "place": 3, "block": 4,
    "push": 5, "to": 6, "target": 7, "reach": 8, "the": 9, "red": 10
}

tokenized_commands = []
for cmd in commands:
    tokens = [vocab.get(word, 0) for word in str(cmd).lower().split()]
    while len(tokens) < 5: # എല്ലാ വാചകങ്ങൾക്കും ഒരേ നീളം (Length = 5) നൽകുന്നു
        tokens.append(0)
    tokenized_commands.append(tokens)

commands_tensor = torch.tensor(tokenized_commands, dtype=torch.long)

dataset = TensorDataset(images_tensor, commands_tensor, actions_tensor)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

class MultiTaskVLAModel(nn.Module):
    def __init__(self, vocab_size=15, action_dim=4):
        super().__init__()
        self.vision_net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU()
        )
        self.embedding = nn.Embedding(vocab_size, 24)
        self.lang_net = nn.GRU(24, 64, batch_first=True)
        self.action_head = nn.Sequential(
            nn.Linear(128 + 64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Tanh()
        )

    def forward(self, img, text):
        vis_feat = self.vision_net(img)
        emb = self.embedding(text)
        _, hidden = self.lang_net(emb)
        lang_feat = hidden.squeeze(0)
        combined = torch.cat((vis_feat, lang_feat), dim=1)
        return self.action_head(combined)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MultiTaskVLAModel().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 35
loss_history = []

print(f"Training Multi-Task VLA Model on {device}...")
for epoch in range(epochs):
    total_loss = 0
    for batch_img, batch_cmd, batch_act in dataloader:
        batch_img, batch_cmd, batch_act = batch_img.to(device), batch_cmd.to(device), batch_act.to(device)
        optimizer.zero_grad()
        predictions = model(batch_img, batch_cmd)
        loss = criterion(predictions, batch_act)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    avg_loss = total_loss / len(dataloader)
    loss_history.append(avg_loss)
    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")

torch.save(model.state_dict(), "multitask_vla_brain.pth")
plt.plot(loss_history)
plt.title("Multi-Task VLA Training Loss")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")
plt.savefig("multitask_loss_curve.png")
print("Saved 'multitask_vla_brain.pth' and 'multitask_loss_curve.png'!")
