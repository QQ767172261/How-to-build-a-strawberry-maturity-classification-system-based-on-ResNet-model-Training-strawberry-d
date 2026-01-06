首先拥有——草莓数据集，可用于不同成熟度的草莓分类。jpg格式，划分好训练集、验证集，9:1。有低、中、高三种成熟度，每种共1000多张图片。数据集适用于训练resnet等分类模型![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/880deee4c6444b029685254d2445a0de.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/90a37b213d824b6c86d124370ecd7d16.png)
构建一个基于ResNet模型的草莓成熟度分类系统。我们将使用PyTorch 1.10.0，并提供两个主要程序：一个是`train.py`，用于训练模型；另一个是`predict.py`，用于加载训练好的模型并进行预测。

### 1. 环境准备

首先，确保你已经安装了所需的依赖项。你可以使用以下命令安装这些依赖项：

```bash
pip install torch==1.10.0 torchvision matplotlib opencv-python
```

### 2. 数据集准备

假设你的数据集已经准备好，并且分为训练集和验证集。数据集目录结构如下：

```
strawberry_dataset/
├── train/
│   ├── low/
│   ├── medium/
│   └── high/
├── val/
│   ├── low/
│   ├── medium/
│   └── high/
```

### 3. 数据集类 (`dataset.py`)

```python
import os
import cv2
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose, ToTensor, Normalize, Resize

class StrawberryDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.class_names = ['low', 'medium', 'high']
        self.image_paths = []
        self.labels = []

        for i, class_name in enumerate(self.class_names):
            class_dir = os.path.join(root_dir, split, class_name)
            for image_name in os.listdir(class_dir):
                self.image_paths.append(os.path.join(class_dir, image_name))
                self.labels.append(i)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image)

        return image, label
```

### 4. 训练脚本 (`train.py`)

```python
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet50
from dataset import StrawberryDataset

# Hyperparameters
batch_size = 32
learning_rate = 1e-4
num_epochs = 50
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data transforms
transform = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Datasets
train_dataset = StrawberryDataset(root_dir='strawberry_dataset', split='train', transform=transform)
val_dataset = StrawberryDataset(root_dir='strawberry_dataset', split='val', transform=transform)

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

# Model
model = resnet50(pretrained=True)
model.fc = torch.nn.Linear(model.fc.in_features, 3)  # 3 classes: low, medium, high
model = model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Training loop
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    train_accuracy = correct / total
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}, Accuracy: {train_accuracy:.4f}")
    
    # Validation
    model.eval()
    with torch.no_grad():
        val_loss = 0.0
        correct = 0
        total = 0
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        val_accuracy = correct / total
        print(f"Validation Loss: {val_loss/len(val_loader):.4f}, Accuracy: {val_accuracy:.4f}")

# Save the model
torch.save(model.state_dict(), 'resnet_strawberry.pth')
```

### 5. 预测脚本 (`predict.py`)

```python
import torch
import cv2
import numpy as np
from torchvision.transforms import Compose, ToTensor, Normalize, Resize
from dataset import StrawberryDataset

# Load the trained model
model = resnet50(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 3)  # 3 classes: low, medium, high
model.load_state_dict(torch.load('resnet_strawberry.pth', map_location=torch.device('cpu')))
model.eval()

# Data transforms
transform = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_image(image_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        output = model(image)
        _, predicted = output.max(1)
        predicted_class = predicted.item()
    
    class_names = ['low', 'medium', 'high']
    return class_names[predicted_class]

# Example usage
image_path = 'path_to_your_image.jpg'
predicted_class = predict_image(image_path)
print(f"Predicted class: {predicted_class}")
```

### 6. 运行脚本

1. **训练模型**：
   ```bash
   python train.py
   ```

2. **进行预测**：
   ```bash
   python predict.py
   ```

### 总结

通过以上步骤，你可以构建一个基于ResNet模型的草莓成熟度分类系统。`train.py`用于训练模型，`predict.py`用于加载训练好的模型并进行预测。
