import gymnasium as gym
import gymnasium_robotics
import numpy as np
import cv2

env = gym.make("FetchPickAndPlace-v4", render_mode="rgb_array")

images_data = []
actions_data = []
commands_data = []

tasks = [
    "pick and place block",
    "push block to target",
    "reach the red target"
]

print("Collecting Multi-Task Dataset (150 Episodes total)...")

for task in tasks:
    print(f"Collecting data for: '{task}'...")
    for episode in range(50): # ഓരോ ടാസ്കിനും 50 എപ്പിസോഡുകൾ
        obs, info = env.reset()
        
        for step in range(50):
            img = env.render()
            img_small = cv2.resize(img, (64, 64))
            
            grip_pos = obs["observation"][0:3]
            object_pos = obs["observation"][3:6]
            goal_pos = obs["desired_goal"]
            action = np.zeros(4)
            
            if task == "pick and place block":
                if step < 20:
                    action[:3] = (object_pos - grip_pos) * 5.0
                    action[3] = 1.0 # Open gripper
                elif step < 30:
                    action[3] = -1.0 # Close gripper
                else:
                    action[:3] = (goal_pos - grip_pos) * 5.0
                    action[3] = -1.0
                    
            elif task == "push block to target":
                # ബ്ലോക്കിന്റെ പിന്നിൽ പോയി ലക്ഷ്യസ്ഥാനത്തേക്ക് തള്ളുന്നു
                if step < 20:
                    target_behind = object_pos + np.array([-0.05, 0.0, 0.0])
                    action[:3] = (target_behind - grip_pos) * 5.0
                    action[3] = -1.0 # Keep gripper closed for pushing
                else:
                    action[:3] = (goal_pos - grip_pos) * 4.0
                    action[3] = -1.0
                    
            elif task == "reach the red target":
                # നേരിട്ട് ചുവന്ന പൊട്ടിലേക്ക് കൈ കൊണ്ടുപോകുന്നു
                action[:3] = (goal_pos - grip_pos) * 5.0
                action[3] = 1.0

            action = np.clip(action, -1.0, 1.0)
            
            images_data.append(img_small)
            actions_data.append(action)
            commands_data.append(task)
            
            obs, reward, terminated, truncated, info = env.step(action)

np.savez_compressed(
    "multitask_dataset.npz", 
    images=np.array(images_data, dtype=np.uint8), 
    actions=np.array(actions_data, dtype=np.float32),
    commands=np.array(commands_data)
)

env.close()
print("Success! 7,500 Multi-Task frames saved to 'multitask_dataset.npz'")
