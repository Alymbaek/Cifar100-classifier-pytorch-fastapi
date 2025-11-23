# CIFAR-100 Image Classification API (PyTorch + FastAPI)

This project provides a FastAPI service for image classification on the **CIFAR-100** dataset using a custom VGG-style convolutional neural network built with PyTorch.

Upload an image to the `/predict` endpoint and the API returns one of the 100 CIFAR-100 classes.

---

## 📂 Project Structure

cifar-100/
model/
  model_cifar100_vgg_2.pth # trained model weights
  test_images/ # test images for predictions
  repeat_Cifar100.ipynb # training notebook
  main.py # FastAPI application
  requirements.txt

  
Notebook path:  
`/mnt/data/repeat_Cifar100.ipynb`  
(used to train the final VGG-based model)

---

## 🚀 Features

- Custom-built **VGG-like CNN architecture**  
- Trained on **CIFAR-100** (100 image classes)  
- FastAPI-based inference server  
- Works on CPU & GPU  
- Image preprocessing with torchvision transforms  
- Clean and production-ready project structure  

---

## 📊 Model Performance

Two architectures were tested during training:

### 🔸 **AlexNet-based model**
- Accuracy: **33%**
- Too shallow/inefficient for CIFAR-100 without strong augmentation.

### 🔸 **VGG-style CNN (final model)**
- Accuracy: **45.08%**
- Deeper layers + BatchNorm significantly improved performance.

This accuracy is typical for custom CNNs trained **from scratch** on CIFAR-100 without augmentation or schedulers.

---

## 🔧 Installation

Create a virtual environment and install dependencies:

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

## Example requirements.txt (add your versions):

fastapi
uvicorn
torch
torchvision
pillow


## Running the API

Start the FastAPI app:
uvicorn main:app --host 0.0.0.0 --port 8002

Or if using the __main__ block:
python main.py

## API Endpoint
POST /predict

Upload an image and receive the predicted class.

Example using cURL:
curl -X POST "http://127.0.0.1:8002/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_images/example.png"

Example Response:
{
  "predict": "leopard"
}

You can also access the interactive Swagger documentation at:
http://127.0.0.1:8002/docs/


