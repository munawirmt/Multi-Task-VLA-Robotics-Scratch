import gymnasium as gym
import gymnasium_robotics
import torch
import torch.nn as nn
import cv2
import numpy as np

# 1. മോഡൽ ഘടന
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
model.load_state_dict(torch.load("multitask_vla_brain.pth", map_location=device))
model.eval()

vocab = {
    "<pad>": 0, "pick": 1, "and": 2, "place": 3, "block": 4,
    "push": 5, "to": 6, "target": 7, "reach": 8, "the": 9, "red": 10
}

env = gym.make("FetchPickAndPlace-v4", render_mode="rgb_array")

# വീഡിയോ റെക്കോർഡ് ചെയ്യാനുള്ള സെറ്റപ്പ് (480x560 വലിപ്പത്തിൽ)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_out = cv2.VideoWriter('robot_demo.mp4', fourcc, 15.0, (480, 560))

tasks = [
    "pick and place block",
    "push block to target",
    "reach the red target"
]

print("Running Multi-Task VLA Robot Dashboard & Recording Demo Video...")

for task in tasks:
    tokens = [vocab.get(word, 0) for word in task.lower().split()]
    while len(tokens) < 5:
        tokens.append(0)
    cmd_tensor = torch.tensor([tokens], dtype=torch.long).to(device)
    
    obs, info = env.reset()
    for step in range(55):
        raw_img = env.render() # 480x480 RGB
        img_small = cv2.resize(raw_img, (64, 64))
        
        img_tensor = torch.tensor(img_small, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        img_tensor = img_tensor.to(device)
        
        with torch.no_grad():
            action = model(img_tensor, cmd_tensor).cpu().numpy()[0]
            
        obs, reward, terminated, truncated, info = env.step(action)
        
        # OpenCV ഡാഷ്‌ബോർഡ് ഡിസൈൻ ചെയ്യുന്നു (480x560)
        frame_bgr = cv2.cvtColor(raw_img, cv2.COLOR_RGB2BGR)
        frame_bgr = cv2.resize(frame_bgr, (480, 480))
        dashboard = np.zeros((560, 480, 3), dtype=np.uint8)
        dashboard[80:560, 0:480] = frame_bgr
        
        # മുകളിലെ കറുത്ത ബാറിൽ AI വിവരങ്ങൾ എഴുതുന്നു
        cv2.putText(dashboard, f"COMMAND: {task.upper()}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        act_str = f"AI Action -> X:{action[0]:.2f} Y:{action[1]:.2f} Z:{action[2]:.2f} Grip:{action[3]:.2f}"
        cv2.putText(dashboard, act_str, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        
        cv2.imshow("VLA Physical AI Robot - Live Telemetry", dashboard)
        video_out.write(dashboard)
        
        if cv2.waitKey(40) & 0xFF == ord('q'):
            break

video_out.release()
env.close()
cv2.destroyAllWindows()
print("Demo Complete! Video saved as 'robot_demo.mp4'")
